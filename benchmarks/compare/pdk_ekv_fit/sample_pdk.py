#!/usr/bin/env python3
"""Stage 0/1 — PDK smoke check and BSIM4 ground-truth characterisation.

Run ``python3 sample_pdk.py --smoke`` first: it verifies that every corner of
the installed PDK loads in ``ngspice-47``, audits the instantiation syntax and
the W/L unit scale, and checks that the DC currents are physically sane
(FF > TT > SS, tens-to-hundreds of uA at W/L ~ 10).

``python3 sample_pdk.py`` then writes one clean ``.npz`` per
(polarity, corner, length) slot into ``work/data/``:

    vgs/id        DC transfer family at Vds = VDD/2 and 50 mV, Vsb in {0,.3,.6}
    vds/id        DC output family at five gate biases
    cv            full 4x4 terminal admittance matrix at 1 MHz
    noise         drain-current noise PSD from 1 Hz to 100 MHz

Every dataset is raw BSIM4 from the untouched foundry library; nothing here
knows about Zym.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import pdk_ekv as P

# Bias sets shared by the AC and noise stages.
#: sky130 01v8 PMOS has |VTH0| ~ 1.06 V, so a |VGS| = VDD/2 bias leaves the
#: PMOS in weak inversion.  Every bias set below therefore spans 0.5 .. 0.95 of
#: VDD so that *both* polarities sweep weak -> moderate -> strong inversion.
#: Output-family gate biases: five curves spanning 0 .. V_DD (0, 1/4, 1/2, 3/4, 1).
FAMILY_FRACS = (0.0, 0.25, 0.50, 0.75, 1.00)

CV_BIASES = (  # (|VGS|/VDD, |VDS|/VDD, |VSB|)
    (0.50, 0.50, 0.0),   # weak / moderate inversion, saturation
    (0.60, 0.50, 0.0),
    (0.70, 0.50, 0.0),   # strong inversion, saturation
    (0.85, 0.50, 0.0),
    (0.70, 0.05, 0.0),   # triode
    (0.60, 0.05, 0.30),  # triode with body bias
)

NOISE_BIASES = (  # (|VGS|/VDD, |VDS|/VDD)
    (0.60, 0.50),   # moderate inversion saturation
    (0.85, 0.50),   # strong inversion saturation
)

HDR = """.lib "%s" %s
"""


def pol_sign(polarity: str) -> float:
    return 1.0 if polarity == "n" else -1.0


def dev(pdk: P.Pdk, polarity: str, name: str, d: str, g: str, s: str, b: str,
        w: float, l: float) -> str:
    return P.device_line(pdk, name, d, g, s, b, w, l, polarity)


# ---------------------------------------------------------------------------
# smoke check
# ---------------------------------------------------------------------------


def smoke(pdk: P.Pdk) -> dict:
    """Loads each corner and checks DC sanity + instantiation scale.

    Both polarities use the same source-at-0 V reference frame with the gate /
    drain sign-flipped for PMOS, so ``|Id|`` is directly comparable.
    """
    print(f"PDK: {pdk.label}   ngspice: {P.ngspice_version()}")
    vdd = pdk.vdd
    vhalf = vdd / 2.0
    results = {}
    for corner in P.CORNERS:
        lines = [f".lib \"{P.SKY130_LIB}\" {corner}"] if pdk.family == "sky130" else [
            f'.include "{P.GF180_DESIGN}"',
            f'.lib "{P.GF180_ROOT/"models/ngspice/sm141064.ngspice"}" {pdk.corner_names[corner]}',
        ]
        lines += [
            # NMOS at the analog length, W/L = 10
            f"VGN gn 0 {vhalf:.6g}", "VSN sn 0 0", "VBN bn 0 0",
            dev(pdk, "n", "n", "dn", "gn", "sn", "bn", pdk.nmos_w, pdk.l_analog),
            f"VDN dn 0 {vhalf:.6g}",
            # PMOS at the analog length.  sky130's |VTH0| is ~1.06 V, so VDD/2
            # alone would sit below threshold; 0.85*VDD is the fair "moderate
            # inversion" comparison point and VDD/2 is logged separately.
            f"VGP gp 0 {-0.85 * vdd:.6g}", "VSP sp 0 0", "VBP bp 0 0",
            dev(pdk, "p", "p", "dp", "gp", "sp", "bp", pdk.pmos_w, pdk.l_analog),
            f"VDP dp 0 {-vhalf:.6g}",
            f"VHP hp 0 {-vhalf:.6g}", "VSPH sph 0 0", "VBPH bph 0 0",
            dev(pdk, "p", "h", "dhp", "hp", "sph", "bph", pdk.pmos_w, pdk.l_analog),
            f"VDHP dhp 0 {-vhalf:.6g}",
            # NMOS at minimum length
            f"VGM gm 0 {vhalf:.6g}", "VSM sm 0 0", "VBM bm 0 0",
            dev(pdk, "n", "m", "dm", "gm", "sm", "bm", pdk.nmos_w_min, pdk.l_min),
            f"VDM dm 0 {vhalf:.6g}",
            ".control",
            "op",
        ]
        for inst, pol in (("n", "n"), ("p", "p"), ("m", "n"), ("h", "p")):
            model = P.bsim_name(pdk, pol)
            for key in ("id", "gm", "cgg", "vth", "gds", "cgso"):
                lines.append(f"let {inst}_{key} = @m.x{inst}.{model}[{key}]")
                lines.append(f'echo "VAL {inst} {key}=" $&{inst}_{key}')
        lines += [".endc", ".end"]
        res = P.run_ngspice("\n".join(lines) + "\n", f"smoke_{pdk.family}_{corner}")
        vals = {}
        for line in res.stdout.splitlines():
            text = line.strip()
            if text.startswith("VAL "):
                _, inst, rest = text.split(None, 2)
                key, value = rest.split("=")
                try:
                    vals[f"{inst}_{key.strip()}"] = float(value)
                except ValueError:
                    pass
        ok = res.ok and bool(vals)
        results[corner] = {
            "ok": ok,
            "id_nmos": abs(vals.get("n_id", 0.0)),
            "gm_nmos": abs(vals.get("n_gm", 0.0)),
            "cgg_nmos": abs(vals.get("n_cgg", 0.0)),
            "id_pmos": abs(vals.get("p_id", 0.0)),
            "id_pmos_half": abs(vals.get("h_id", 0.0)),
            "gm_pmos": abs(vals.get("p_gm", 0.0)),
            "id_nmin": abs(vals.get("m_id", 0.0)),
            "vth_nmos": abs(vals.get("n_vth", 0.0)),
            "gds_nmos": abs(vals.get("n_gds", 0.0)),
            "wall_s": res.wall_s,
        }
        r = results[corner]
        print(
            f"  {corner:>3}  id_n={r['id_nmos'] * 1e6:9.3f} uA  "
            f"gm_n={r['gm_nmos'] * 1e6:8.3f} uS  "
            f"cgg_n={r['cgg_nmos'] * 1e15:7.3f} fF  "
            f"id_p@.85VDD={r['id_pmos'] * 1e6:8.3f} uA  "
            f"id_nmin={r['id_nmin'] * 1e6:8.3f} uA  "
            f"[{'ok' if ok else 'FAIL'} {res.wall_s:.1f}s]"
        )

    tt, ff, ss = (results[c]["id_nmos"] for c in ("tt", "ff", "ss"))
    ordered = ff > tt > ss
    sane = all(10e-6 <= results[c]["id_nmos"] <= 3e-3 for c in P.CORNERS)
    sane = sane and all(10e-6 <= results[c]["id_pmos"] <= 3e-3 for c in P.CORNERS)
    sane = sane and all(results[c]["id_nmin"] > 10e-6 for c in P.CORNERS)
    print(
        f"  corner ordering FF>TT>SS: {'yes' if ordered else 'NO'}  "
        f"(ff/tt={ff / tt:.3f}, ss/tt={ss / tt:.3f}); "
        f"current magnitude sane: {'yes' if sane else 'NO'}"
    )
    print(
        "  note: sky130 01v8 |VTH0(PMOS)| ~= 1.06 V, so |VGS| = VDD/2 is below "
        f"threshold: I_D = {results['tt']['id_pmos_half'] * 1e6:.3f} uA at TT "
        "(logged, not used as the sanity reference)"
    )
    return {"corners": results, "ordered": bool(ordered), "sane": bool(sane),
            "pdk": pdk.family, "ngspice": P.ngspice_version(),
            "vdd": vdd, "l_analog": pdk.l_analog, "l_min": pdk.l_min}


# ---------------------------------------------------------------------------
# DC transfer family
# ---------------------------------------------------------------------------


def deck_transfer(pdk: P.Pdk, geom: P.Geometry, w: float, l: float) -> tuple[str, list]:
    """Shared-gate transfer sweep: 3 Vsb x 2 Vds devices, one `.dc`."""
    sgn = pol_sign(geom.polarity)
    vdd = pdk.vdd
    combos = []
    for vsb in P.VSB_VALUES:
        for vds in (vdd / 2.0, P.VDS_LINEAR):
            combos.append((vsb, vds))
    head = P.corner_lib(pdk) + (f" {geom.corner}" if pdk.family == "sky130" else "") + "\n"
    lines = [f".lib \"{P.SKY130_LIB}\" {geom.corner}"] if pdk.family == "sky130" else [
        f'.include "{P.GF180_DESIGN}"',
        f'.lib "{P.GF180_ROOT/"models/ngspice/sm141064.ngspice"}" {pdk.corner_names[geom.corner]}',
    ]
    lines += ["VG g 0 0"]
    vecs = []
    for i, (vsb, vds) in enumerate(combos):
        lines += [
            # source is at 0 V, so a reverse body bias is V_bulk = -sgn*V_SB
            f"VB{i} b{i} 0 {-sgn * vsb:.6g}",
            dev(pdk, geom.polarity, f"t{i}", f"d{i}", "g", "0", f"b{i}", w, l),
            f"VD{i} d{i} 0 {sgn * vds:.6g}",
        ]
        vecs.append(f"i(VD{i})")
    if geom.polarity == "n":
        sweep = f"dc VG 0 {vdd:.6g} {P.VGS_STEP:.6g}"
    else:
        sweep = f"dc VG 0 {-vdd:.6g} {-P.VGS_STEP:.6g}"
    lines += [".control", sweep, f"wrdata raw/{geom.tag}_dc.dat {' '.join(vecs)}", ".endc", ".end"]
    return "\n".join(lines), combos


def deck_family(pdk: P.Pdk, geom: P.Geometry, w: float, l: float, vgs_list) -> str:
    sgn = pol_sign(geom.polarity)
    lines = [f".lib \"{P.SKY130_LIB}\" {geom.corner}"] if pdk.family == "sky130" else [
        f'.include "{P.GF180_DESIGN}"',
        f'.lib "{P.GF180_ROOT/"models/ngspice/sm141064.ngspice"}" {pdk.corner_names[geom.corner]}',
    ]
    for i, vgs in enumerate(vgs_list):
        lines += [
            f"VB{i} f b{i} 0 0" if False else f"VB{i} b{i} 0 0",
            f"VG{i} g{i} 0 {sgn * vgs:.6g}",
            dev(pdk, geom.polarity, f"f{i}", f"d{i}", f"g{i}", "0", f"b{i}", w, l),
            f"VD{i} d{i} 0 0",
        ]
    lines += [".control"]
    for i in range(len(vgs_list)):
        lines += [f"dc VD{i} 0 {sgn * pdk.vdd:.6g} {sgn * P.VDS_STEP:.6g}",
                  f"wrdata raw/{geom.tag}_fam{i}.dat i(VD{i})"]
    lines += [".endc", ".end"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# capacitance matrix (1 MHz small-signal admittance)
# ---------------------------------------------------------------------------

TERMS = ("g", "d", "s", "b")


def deck_cv(pdk: P.Pdk, geom: P.Geometry, w: float, l: float) -> tuple[str, list]:
    sgn = pol_sign(geom.polarity)
    vdd = pdk.vdd
    lines = [f".lib \"{P.SKY130_LIB}\" {geom.corner}"] if pdk.family == "sky130" else [
        f'.include "{P.GF180_DESIGN}"',
        f'.lib "{P.GF180_ROOT/"models/ngspice/sm141064.ngspice"}" {pdk.corner_names[geom.corner]}',
    ]
    copies = []
    for bi, (avgs, avds, vsb) in enumerate(CV_BIASES):
        vgs, vds = avgs * vdd, avds * vdd
        for drive in TERMS:
            cid = f"{bi}{drive}"
            copies.append((bi, drive, cid))
            dc = {"g": sgn * vgs, "d": sgn * vds, "s": 0.0, "b": -sgn * vsb}
            for t in TERMS:
                ac = 1.0 if t == drive else 0.0
                lines.append(f"V{t.upper()}{cid} {t}{cid}e 0 dc {dc[t]:.6g} ac {ac}")
                lines.append(f"R{t.upper()}{cid} {t}{cid}e {t}{cid}i 1")
            lines.append(dev(pdk, geom.polarity, cid, f"d{cid}i", f"g{cid}i",
                             f"s{cid}i", f"b{cid}i", w, l))
    lines.append(".control")
    lines.append("ac lin 1 1e6 1e6")
    for bi, drive, cid in copies:
        for t in TERMS:
            lines.append(f"let {t}r{cid} = real(v({t}{cid}e)-v({t}{cid}i))")
            lines.append(f"let {t}i{cid} = imag(v({t}{cid}e)-v({t}{cid}i))")
        vecs = []
        for t in TERMS:
            vecs += [f"{t}r{cid}", f"{t}i{cid}"]
        lines.append(f"wrdata raw/{geom.tag}_cv_{bi}_{drive}.dat {' '.join(vecs)}")
    lines += [".endc", ".end"]
    return "\n".join(lines), [(bi, drive, cid) for bi, drive, cid in copies]


# ---------------------------------------------------------------------------
# noise
# ---------------------------------------------------------------------------


def deck_noise(pdk: P.Pdk, geom: P.Geometry, w: float, l: float, id_sat) -> str:
    sgn = pol_sign(geom.polarity)
    vdd = pdk.vdd
    lines = [f".lib \"{P.SKY130_LIB}\" {geom.corner}"] if pdk.family == "sky130" else [
        f'.include "{P.GF180_DESIGN}"',
        f'.lib "{P.GF180_ROOT/"models/ngspice/sm141064.ngspice"}" {pdk.corner_names[geom.corner]}',
    ]
    rail = "vdd" if geom.polarity == "n" else "vneg"
    lines += [f"VDD vdd 0 {vdd}" if geom.polarity == "n" else f"VNEG vneg 0 {-vdd}"]
    for i, (avgs, avds) in enumerate(NOISE_BIASES):
        vgs, vds = avgs * vdd, avds * vdd
        # Load resistor chosen from the *saturation* current so the device sits
        # at the requested |VDS| rather than being dragged into triode.
        drop = (vdd - vds) if geom.polarity == "n" else vds
        rl = max(drop / max(id_sat[i], 1e-9), 1e-2)
        lines += [f"RL{i} {rail} d{i} {rl:.6g}"]
        lines += [
            f"VG{i} g{i} 0 dc {sgn * vgs:.6g} ac 1",
            dev(pdk, geom.polarity, f"z{i}", f"d{i}", f"g{i}", "0", "0", w, l),
        ]
    lines += [".control"]
    name = P.bsim_name(pdk, geom.polarity) if pdk.family == "sky130" else (
        "nfet_03v3" if geom.polarity == "n" else "pfet_03v3")
    for i in range(len(NOISE_BIASES)):
        lines += [
            # every `noise` creates TWO plots: noiseN = spectral density (odd
            # indices), noiseN+1 = integrated noise (even indices).
            f"noise v(d{i}) VG{i} dec 10 1 100meg",
            f"setplot noise{2 * i + 1}",
            f"wrdata raw/{geom.tag}_nz{i}.dat onoise_spectrum inoise_spectrum",
            f"setplot noise{2 * i + 2}",
            f"wrdata raw/{geom.tag}_nzi{i}.dat onoise_total inoise_total",
        ]
    lines += ["op"]
    for i in range(len(NOISE_BIASES)):
        for key in ("id", "gm", "gds", "cgg", "vth", "vds", "vgs"):
            lines.append(f"let op{i}_{key} = @m.xz{i}.{name}[{key}]")
        for key in ("id", "gm", "gds", "cgg", "vth", "vds", "vgs"):
            lines.append(f'echo "OP{i}_{key.upper()}=" $&op{i}_{key}')
    lines += [".endc", ".end"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def sample_geometry(pdk: P.Pdk, geom: P.Geometry) -> dict:
    w, l = P.geometry_of(pdk, geom)
    out = {"w": w, "l": l, "polarity": geom.polarity, "corner": geom.corner,
           "length": geom.length, "vdd": pdk.vdd}

    # --- DC transfer -------------------------------------------------------
    deck, combos = deck_transfer(pdk, geom, w, l)
    res = P.run_ngspice(deck, f"{geom.tag}_dc")
    if not res.ok:
        print(res.stdout[-2000:], res.stderr[-2000:])
        raise RuntimeError(f"transfer sweep failed for {geom.tag}")
    data = P.wrdata(P.RAW / f"{geom.tag}_dc.dat", len(combos))
    vgs = np.abs(np.arange(0.0, pdk.vdd + P.VGS_STEP * 0.5, P.VGS_STEP))
    idt = np.abs(data).T
    out["dc_vsb"] = np.array([c[0] for c in combos])
    out["dc_vds"] = np.array([c[1] for c in combos])
    out["dc_vgs"] = vgs
    out["dc_id"] = idt

    # --- output family -----------------------------------------------------
    vgs_list = [f * pdk.vdd for f in FAMILY_FRACS]
    deck = deck_family(pdk, geom, w, l, vgs_list)
    res = P.run_ngspice(deck, f"{geom.tag}_fam")
    if not res.ok:
        print(res.stdout[-2000:], res.stderr[-2000:])
        raise RuntimeError(f"output family failed for {geom.tag}")
    vds_axis = np.arange(0.0, pdk.vdd + P.VDS_STEP * 0.5, P.VDS_STEP)
    fam = []
    for i in range(len(vgs_list)):
        arr = P.wrdata(P.RAW / f"{geom.tag}_fam{i}.dat", 1)
        fam.append(np.abs(arr[:, 0]))
    out["fam_vgs"] = np.array(vgs_list)
    out["fam_vds"] = vds_axis
    out["fam_id"] = np.array(fam)

    # --- capacitance matrix ------------------------------------------------
    deck, copies = deck_cv(pdk, geom, w, l)
    res = P.run_ngspice(deck, f"{geom.tag}_cv")
    if not res.ok:
        print(res.stdout[-2000:], res.stderr[-2000:])
        raise RuntimeError(f"CV failed for {geom.tag}")
    omega = 2.0 * np.pi * 1e6
    nb = len(CV_BIASES)
    cmat = np.zeros((nb, 4, 4))
    for bi, drive, cid in copies:
        arr = P.wrdata(P.RAW / f"{geom.tag}_cv_{bi}_{drive}.dat", 8)
        vals = arr[0]  # single frequency point -> (re, im) per terminal
        cur = np.array([vals[2 * k] + 1j * vals[2 * k + 1] for k in range(4)])
        cmat[bi, TERMS.index(drive), :] = cur.imag / omega
    out["cv_biases"] = np.array(CV_BIASES)
    out["cv_cmat"] = cmat

    # --- noise -------------------------------------------------------------
    # saturation current (vsb = 0, vds = VDD/2) at each noise gate bias
    sat_curve = out["dc_id"][0]                      # (vsb=0, vds=VDD/2)
    id_sat = []
    for avgs, _avds in NOISE_BIASES:
        idx = min(int(round(avgs * pdk.vdd / P.VGS_STEP)), len(vgs) - 1)
        id_sat.append(max(float(sat_curve[idx]), 1e-7))
    deck = deck_noise(pdk, geom, w, l, id_sat)
    res = P.run_ngspice(deck, f"{geom.tag}_nz")
    if not res.ok:
        print(res.stdout[-3000:], res.stderr[-2000:])
        raise RuntimeError(f"noise failed for {geom.tag}")
    opv = {}
    for line in res.stdout.splitlines():
        for i in range(len(NOISE_BIASES)):
            for key in ("ID", "GM", "GDS", "CGG", "VTH"):
                tag = f"OP{i}_{key}="
                if line.strip().startswith(tag):
                    opv[f"{i}_{key.lower()}"] = abs(float(line.split("=")[1]))
    nz = []
    nz_int = []
    for i in range(len(NOISE_BIASES)):
        arr = P.wrdata(P.RAW / f"{geom.tag}_nz{i}.dat", 2)
        # ngspice reports *amplitude* spectral densities (V/sqrt(Hz)); Sq. later
        nz.append(arr)
        nz_int.append(P.wrdata(P.RAW / f"{geom.tag}_nzi{i}.dat", 2)[0])
    out["nz_biases"] = np.array(NOISE_BIASES)
    out["nz_freq"] = P.wrdata_scale(P.RAW / f"{geom.tag}_nz0.dat")
    out["nz_onoise"] = np.array([a[:, 0] for a in nz])
    out["nz_inoise"] = np.array([a[:, 1] for a in nz])
    out["nz_onoise_total"] = np.array([a[0] for a in nz_int])
    out["nz_inoise_total"] = np.array([a[1] for a in nz_int])
    for key in ("id", "gm", "gds", "cgg", "vth", "vds", "vgs"):
        out[f"nz_op_{key}"] = np.array(
            [opv.get(f"{i}_{key}", float("nan")) for i in range(len(NOISE_BIASES))]
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="only run the corner smoke check")
    ap.add_argument("--only", default=None, help="restrict to one geometry tag")
    args = ap.parse_args(argv)

    P.ensure_dirs()
    pdk = P.load_pdk_choice()
    if not P.pdk_available(pdk):
        print("no PDK installed; run setup_pdk.sh first", file=sys.stderr)
        return 2

    report = smoke(pdk)
    (P.DATA / "smoke.json").write_text(__import__("json").dumps(report, indent=2))
    if not (report["ordered"] and report["sane"]):
        print("smoke check failed: refusing to sample", file=sys.stderr)
        return 1
    if args.smoke:
        return 0

    for geom in P.sizes(pdk):
        if args.only and geom.tag != args.only:
            continue
        t0 = __import__("time").perf_counter()
        d = sample_geometry(pdk, geom)
        np.savez(P.DATA / f"bsim_{geom.tag}.npz", **d)
        print(
            f"  {geom.tag:>12}  W={d['w'] * 1e6:5.2f}um L={d['l'] * 1e6:5.2f}um  "
            f"id(max)={d['dc_id'].max() * 1e6:8.2f}uA  "
            f"cgg={d['cv_cmat'][2, 0, 0] * 1e15:7.3f}fF  "
            f"[{__import__('time').perf_counter() - t0:.1f}s]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
