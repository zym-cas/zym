"""Circuit IR with matched ngspice (raw PDK BSIM4) and Zym (extracted EKV) emitters.

Every circuit in Stage 3 is described once, as a flat device/source list, and
then emitted twice:

* ``emit_ngspice``    -> a ``.cir`` deck instantiating the foundry devices
* ``build_zym``       -> a ``NonlinearNetlist`` instantiating the extracted
                         ``LEVEL=44`` EKV cards

Because both engines see the *same topology, the same numeric geometry and the
same source values*, every difference in the scorecards is a model difference
rather than a netlist difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import zym

import pdk_ekv as P

UT = P.__dict__.get("UT")  # not defined here; kept explicit below
BOLTZMANN = 1.380649e-23
CHARGE_Q = 1.602176634e-19
TEMP_K = 300.15
UT = BOLTZMANN * TEMP_K / CHARGE_Q


@dataclass
class Dev:
    name: str
    pol: str          # "n" | "p"
    d: str
    g: str
    s: str
    b: str
    w: float
    l: float


@dataclass
class Src:
    name: str
    p: str
    n: str
    dc: float
    ac: float = 0.0
    kind: str = "v"   # "v" | "i"
    sine: tuple | None = None    # (offset, amp, freq) for harmonic balance


@dataclass
class Cap:
    name: str
    p: str
    n: str
    value: float


@dataclass
class Res:
    name: str
    p: str
    n: str
    value: float


@dataclass
class Ind:
    name: str
    p: str
    n: str
    value: float


@dataclass
class Circuit:
    name: str
    devices: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    caps: list = field(default_factory=list)
    resistors: list = field(default_factory=list)
    inductors: list = field(default_factory=list)

    def nodes(self) -> list[str]:
        out = ["0"]
        for d in self.devices:
            for n in (d.d, d.g, d.s, d.b):
                if n not in out:
                    out.append(n)
        for s in self.sources:
            for n in (s.p, s.n):
                if n not in out:
                    out.append(n)
        for c in list(self.caps) + list(self.resistors) + list(self.inductors):
            for n in (c.p, c.n):
                if n not in out:
                    out.append(n)
        return out

    def source_index(self, name: str) -> int:
        for i, s in enumerate(self.sources):
            if s.name == name:
                return i
        raise KeyError(name)


# ---------------------------------------------------------------------------
# ngspice emission
# ---------------------------------------------------------------------------


def ng_name(s: Src) -> str:
    """SPICE element name: the first letter selects the device type."""
    return f"{s.kind.upper()}{s.name}"


def emit_ngspice(c: Circuit, pdk: P.Pdk, corner: str) -> str:
    lines = [f"* {c.name}"]
    if pdk.family == "sky130":
        lines.append(f'.lib "{P.SKY130_LIB}" {corner}')
    else:
        lines.append(f'.include "{P.GF180_DESIGN}"')
        lines.append(f'.lib "{P.GF180_ROOT / "models/ngspice/sm141064.ngspice"}" '
                     f'{pdk.corner_names[corner]}')
    for s in c.sources:
        if s.kind == "v":
            ac = f" ac {s.ac:g}" if s.ac else ""
            if s.sine is not None:
                off, amp, freq = s.sine
                lines.append(f"{ng_name(s)} {s.p} {s.n} dc {s.dc:.9g}{ac} "
                             f"sin({off:.9g} {amp:.9g} {freq:.9g})")
            else:
                lines.append(f"{ng_name(s)} {s.p} {s.n} dc {s.dc:.9g}{ac}")
        else:
            lines.append(f"{ng_name(s)} {s.p} {s.n} dc {s.dc:.9g}")
    for r in c.resistors:
        lines.append(f"R{r.name} {r.p} {r.n} {r.value:.9g}")
    for cap in c.caps:
        lines.append(f"C{cap.name} {cap.p} {cap.n} {cap.value:.9g}")
    for ind in c.inductors:
        lines.append(f"L{ind.name} {ind.p} {ind.n} {ind.value:.9g}")
    for d in c.devices:
        lines.append(P.device_line(pdk, d.name, d.d, d.g, d.s, d.b, d.w, d.l, d.pol))
    return "\n".join(lines) + "\n"


def bsim_ref(pdk: P.Pdk, d: Dev) -> str:
    """ngspice ``@m.<dev>[param]`` path for one device."""
    if pdk.family == "sky130":
        model = "nfet_01v8" if d.pol == "n" else "pfet_01v8"
        return f"m.x{d.name}.msky130_fd_pr__{model}"
    return f"m.{d.name}" + ("nfet_03v3" if d.pol == "n" else "pfet_03v3")


# ---------------------------------------------------------------------------
# Zym emission
# ---------------------------------------------------------------------------


def _map_nodes(net, c: Circuit):
    """Maps circuit node names to (node id, MNA unknown index).

    Ground is node 0 and the node unknowns are laid out first, so a node with
    id ``n >= 1`` occupies unknown ``n - 1``.  ``NonlinearDcPlan`` /
    ``NoisePlan`` probes and the transient probe list take these unknown
    indices, while ``CoupledDcAcAdjointPlan`` takes node ids.
    """
    node = {"0": 0}
    for n in c.nodes():
        if n not in node:
            node[n] = net.node(n)
    unk = {n: (0 if i == 0 else i - 1) for n, i in node.items()}
    return node, unk


def build_zym(c: Circuit, lib: dict, dummy_param: str = "_p",
              ctx_piml=None) -> dict:
    """Instantiates the circuit with the extracted EKV cards.

    ``lib`` maps ``(polarity, length_class)`` -> parameter dict.  A card may
    carry a ``_piml`` entry (Batch C12g): the extracted EKV device is then
    stamped together with its symmetry-preserving `tanh` residual, built in the
    shared ``ctx_piml`` context.
    """
    net = zym.NonlinearNetlist()
    if ctx_piml is None and any(c.get("_piml") is not None for c in lib.values()):
        ctx_piml = zym.Context()
    net.add_param(dummy_param)
    node, unk = _map_nodes(net, c)
    elem = {}
    for r in c.resistors:
        elem[r.name] = net.add_resistor(node[r.p], node[r.n], r.value)
    for cap in c.caps:
        elem[cap.name] = net.add_capacitor(node[cap.p], node[cap.n], cap.value)
    for ind in c.inductors:
        elem[ind.name] = net.add_inductor(node[ind.p], node[ind.n], ind.value)
    for d in c.devices:
        key = (d.pol, "min" if d.l < 0.2e-6 else "analog")
        p = lib[key]
        if p.get("_piml") is not None and ctx_piml is not None:
            import piml_ekv as PI

            m = p["_piml"]
            PI.add_piml_device(
                net, ctx_piml, pol=d.pol, d=node[d.d], g=node[d.g],
                s=node[d.s], b=node[d.b], w=d.w, l=d.l, card=p,
                weights=m["weights"], iscale=m["iscale"], q_scale=m["q_scale"],
                w_ref=m["w_ref"], name=d.name,
            )
            continue
        net.add_ekv_mos(
            node[d.d], node[d.g], node[d.s], node[d.b],
            w=d.w, l=d.l, kp=p["kp"], vto=p["vto"],
            n=p.get("n", 1.3), lambda_expr=p.get("lam", 0.0),
            ut=UT, gamma=p.get("gamma", 0.0), phi=p.get("phi", 0.7),
            cox=p["cox"], cgso=p["cgso"], cgdo=p["cgdo"], cgbo=p["cgbo"],
            cbd=p["cbd"], cbs=p["cbd"], pb=p["pb"], mj=p["mj"],
            kf=p.get("kf", 0.0), af=p.get("af", 1.0), ef=p.get("ef", 1.0),
            # Batch C12d smooth short-channel terms.  Omitting these here (the
            # `add_ekv_mos` path) while the exported `.cir` card carries them is
            # what made the Stage 3c round-trip disagree by 14.5 % on gain.
            dibl=p.get("dibl", 0.0), theta=p.get("theta", 0.0),
            lambda_clm=p.get("lambda_clm", 0.0), v_clm=p.get("v_clm", 0.5),
            ntnoi=p.get("ntnoi", 1.0),
            # C12f core EKV 2.6/3.0 terms.
            n0=p.get("n0", 1.0), ucrit=p.get("ucrit", 0.0),
            dl=p.get("dl", 0.0), dlc=p.get("dlc", 0.0),
            pmos=(d.pol == "p"), name=d.name,
        )
    for s in c.sources:
        if s.kind == "v":
            elem[s.name] = net.add_vsrc(node[s.p], node[s.n], s.dc)
        else:
            elem[s.name] = net.add_isrc(node[s.p], node[s.n], s.dc)
    return {"net": net, "node": node, "unk": unk, "elem": elem, "params": [1.0]}


def zym_ac(c: Circuit, ctx: dict, out_p: str, out_n: str, excitation: str,
           omegas: np.ndarray):
    net = ctx["net"]
    plan = net.compile_dc_plan()
    dc = plan.solve_single(ctx["params"])
    ac = plan.linearize_ac_plan(dc, ctx["params"], ctx["node"][out_p],
                                ctx["node"].get(out_n, 0), ctx["elem"][excitation], 0.0)
    vals = np.array([complex(*v) for v in ac.sweep([float(w) for w in omegas])])
    return dc, ac, vals


# ---------------------------------------------------------------------------
# the three benchmark circuits
# ---------------------------------------------------------------------------


def inverter(w_n, w_p, l, name="x"):
    """A single CMOS inverter stage: input `in`, output `out`."""
    return [
        Dev(f"{name}n", "n", "out", "in", "0", "0", w_n, l),
        Dev(f"{name}p", "p", "out", "in", "vdd", "vdd", w_p, l),
    ]


def build_inverter(w_n, w_p, l, c_load=0.0, vdd=1.8, name="inv"):
    c = Circuit("inverter")
    c.devices = inverter(w_n, w_p, l, "a")
    c.sources = [Src("vdd", "vdd", "0", vdd), Src("in", "in", "0", 0.0, 1.0)]
    if c_load:
        c.caps = [Cap("l", "out", "0", c_load)]
    return c


def build_ring(w_n, w_p, l, stages=5, vdd=1.8, c_stage=5e-15):
    """Five-stage CMOS ring oscillator (free running).

    ``c_stage`` is an explicit per-stage load made of wire + fan-out
    capacitance; without it the node capacitance is only the device's own few
    femtofarads and the edge rate becomes unrealistically stiff.
    """
    c = Circuit("ring5")
    c.sources = [Src("vdd", "vdd", "0", vdd)]
    if c_stage:
        c.caps = [Cap(f"c{k}", f"out{k}", "0", c_stage) for k in range(stages)]
    for k in range(stages):
        out = "out0" if k == stages - 1 else f"out{k + 1}"
        inp = "out0" if k == 0 else f"out{k}"
        c.devices += inverter(w_n, w_p, l, f"s{k}")[:1]
        c.devices += [Dev(f"s{k}p", "p", out, inp, "vdd", "vdd", w_p, l)]
        c.devices[-2].d = out
        c.devices[-2].g = inp
    return c


def build_ota(w_in, w_load, w_tail, l, vdd=1.8, cl=1e-12, vcm=None, vbias=None,
              suffix="", rload=None, cpad=None, rsrc=None, rtail=None,
              rleak=None):
    """Five-transistor single-ended CMOS OTA.

    ``out`` is the drain of the input device M2 (loaded by the PMOS mirror
    device M4); ``tail`` is the common source node.  ``suffix`` renames every
    node and element so that many independent copies can share one deck (that
    is how the in-process ngspice sweep gets 100 operating conditions out of a
    single PDK load).
    """
    def n(x):
        return x if x == "0" else x + suffix

    c = Circuit("ota5" + suffix)
    c.devices = [
        Dev("m1" + suffix, "n", n("d1"), n("inp"), n("tail"), "0", w_in, l),
        Dev("m2" + suffix, "n", n("out"), n("inn"), n("tail"), "0", w_in, l),
        Dev("m3" + suffix, "p", n("d1"), n("d1"), n("vdd"), n("vdd"), w_load, l),
        Dev("m4" + suffix, "p", n("out"), n("d1"), n("vdd"), n("vdd"), w_load, l),
        Dev("m5" + suffix, "n", n("tails") if rtail else n("tail"),
            n("vb"), "0", "0", w_tail, l),
    ]
    c.sources = [
        Src("vdd" + suffix, n("vdd"), "0", vdd),
        Src("inp" + suffix, n("inps") if rsrc else n("inp"), "0", vcm, 1.0),
        Src("inn" + suffix, n("inn"), "0", vcm, 0.0),
        Src("vbias" + suffix, n("vb"), "0", vbias),
    ]
    c.caps = [Cap("l" + suffix, n("out"), "0", cl)]
    c.resistors = []
    if rsrc:
        c.resistors.append(Res("rs" + suffix, n("inps"), n("inp"), rsrc))
    if rtail:
        c.resistors.append(Res("rt" + suffix, n("tails"), n("tail"), rtail))
    if rleak:
        c.resistors.append(Res("rk" + suffix, n("d1"), "0", rleak))
    if rload:
        c.resistors.append(Res("rl" + suffix, n("out"), "0", rload))
    if cpad:
        c.caps.append(Cap("cp" + suffix, n("inp"), "0", cpad))
    return c


def build_rf(w_in, w_load, l, lg, vdd=1.8, vg=None, vbias=None, amp=0.01, f0=1e8):
    """Common-source RF amplifier: NMOS driver + PMOS current-source load and
    an inductor peaking the drain."""
    c = Circuit("rf_amp")
    c.devices = [
        Dev("m1", "n", "out", "g", "0", "0", w_in, l),
        Dev("m2", "p", "out", "vb", "vdd", "vdd", w_load, l),
    ]
    c.sources = [
        Src("vin", "g", "0", vg, 1.0, sine=(vg, amp, f0)),
        Src("vdd", "vdd", "0", vdd),
        Src("vbias", "vb", "0", vbias),
    ]
    c.inductors = [Ind("l", "vdd", "out", lg)]
    return c
