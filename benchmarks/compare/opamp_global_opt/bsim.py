"""ngspice-47 Sky130 BSIM4 oracle for the 32-FET SVT op-amp.

All 32 devices use only ``sky130_fd_pr__nfet_01v8`` and
``sky130_fd_pr__pfet_01v8`` at ``L = 0.5 um`` in their characterized analog
bins (``W = 5 um`` NMOS, ``W = 7 um`` PMOS) via integer parallel multiplicity
``m`` (never ``nf > 2``, never narrow ``< 1 um`` devices).
"""

from __future__ import annotations

import cmath
import math
import os
import pathlib
import re
import shutil
import subprocess
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
WORK = HERE / "work"
PDK = HERE.parent / "pdk_ekv_fit" / "work" / "pdk" / "ciel" / "sky130A"
LIB = PDK / "libs.tech" / "ngspice" / "sky130.lib.spice"
CORNERS = ("tt", "ff", "ss")

NFET = "sky130_fd_pr__nfet_01v8"
PFET = "sky130_fd_pr__pfet_01v8"

#: Characterized Sky130 analog bin widths (um) and drawn length (um).
NFET_FINGER_UM = 5.0
PFET_FINGER_UM = 7.0
L_UM = 0.5
W_MAX_UM = 100.0


def ngspice() -> str:
    env_bin = ROOT / ".env-work" / "ngspice47" / "bin" / "ngspice"
    if env_bin.exists():
        return str(env_bin)
    for cand in ("ngspice", "/tmp/ngspice-47/src/ngspice"):
        path = shutil.which(cand) if "/" not in cand else cand
        if path and os.path.exists(path):
            return path
    raise SystemExit("ngspice not found (need ngspice-47 with Sky130 models)")


def header(corner: str) -> str:
    return f'.lib "{LIB}" {corner}\n'


def fingers(width_m: float, is_pmos: bool) -> tuple[float, int]:
    """Return ``(w_um, m)`` in the characterized Sky130 analog bin."""
    finger = PFET_FINGER_UM if is_pmos else NFET_FINGER_UM
    target_um = max(width_m * 1e6, finger)
    m = max(1, int(round(target_um / finger)))
    return finger, m


def device(name: str, d: str, g: str, s: str, b: str, width_m: float,
           is_pmos: bool) -> str:
    sub = PFET if is_pmos else NFET
    w_um, m = fingers(width_m, is_pmos)
    return f"X{name} {d} {g} {s} {b} {sub} w={w_um:g} l={L_UM:g} m={m}"


def run_deck(body: str, analysis: str, tag: str, timeout: int = 120) -> str:
    """Write ``body`` + ``.control`` block, run ngspice-47, return stdout."""
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"bsim_{tag}.cir"
    path.write_text(body + "\n" + analysis + "\n.end\n")
    proc = subprocess.run(
        [ngspice(), "-b", str(path)],
        capture_output=True, text=True, timeout=timeout,
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 or "Error" in out or "error:" in out.lower():
        raise RuntimeError(f"ngspice failed for {tag} (rc={proc.returncode}):\n{out[-2000:]}")
    return out


def parse_print(text: str) -> dict[str, float]:
    """Parse ``name = value`` lines from ngspice stdout."""
    out: dict[str, float] = {}
    for name, value in re.findall(
        r"^\s*([@a-zA-Z][\w().,/\[\]#-]*)\s*=\s*([-+0-9.eE]+)",
        text, re.MULTILINE,
    ):
        try:
            out[name] = float(value)
        except ValueError:
            pass
    return out


def _resolve_key_widths(design: dict, ratios: dict, width_vars: tuple[str, ...]) -> dict[str, float]:
    widths = {v.removeprefix("w_"): float(design[v]) for v in width_vars}
    for key, (base, ratio) in ratios.items():
        widths[key] = float(ratio) * float(design[base])
    return widths


def snap_design_bins(design: dict) -> dict:
    """Snap the 10 width design variables to Sky130 integer bin multiples."""
    from opamp_32t import WIDTH_IS_PMOS, WIDTH_VARS

    out = dict(design)
    for var in WIDTH_VARS:
        bin_um = PFET_FINGER_UM if WIDTH_IS_PMOS[var] else NFET_FINGER_UM
        m = max(1, int(round(float(design[var]) * 1e6 / bin_um)))
        out[var] = m * bin_um * 1e-6
    return out


def _core_netlist_lines(design: dict, schematic: tuple, ratios: dict,
                        width_vars: tuple[str, ...], cl: float = 5e-12) -> list[str]:
    widths = _resolve_key_widths(design, ratios, width_vars)
    lines = [
        f"Iref vdd vcascn {float(design['i_ref']):.8e}",
        f"Rcn vcascn vbn {float(design['r_cn']):.8e}",
        f"Rcp vbp_aux vcascp {float(design['r_cp']):.8e}",
        f"Clp outp 0 {cl:.8e}",
        f"Cln outn 0 {cl:.8e}",
        f"Rc1 o1 miller1 {float(design['r_c']):.8e}",
        f"Cc1 miller1 outp {float(design['c_c']):.8e}",
        f"Rc2 o2 miller2 {float(design['r_c']):.8e}",
        f"Cc2 miller2 outn {float(design['c_c']):.8e}",
        "Rcm1a vcmfb1 mc1a 3000.0",
        f"Ccm1a mc1a o1 {0.5 * float(design['c_cm']):.8e}",
        "Rcm1b vcmfb1 mc1b 3000.0",
        f"Ccm1b mc1b o2 {0.5 * float(design['c_cm']):.8e}",
        "Rcm2a vcmfb2 mc2a 3000.0",
        f"Ccm2a mc2a outp {0.5 * float(design['c_cm']):.8e}",
        "Rcm2b vcmfb2 mc2b 3000.0",
        f"Ccm2b mc2b outn {0.5 * float(design['c_cm']):.8e}",
    ]
    for num, d, g, s, pol, key in schematic:
        src = "0" if s == "gnd" else s
        bulk = "vdd" if pol == "p" else "0"
        lines.append(device(f"M{num}", d, g, src, bulk, widths[key], pol == "p"))
    return lines


def _op_print_vecs(schematic: tuple) -> tuple[list[str], list[str]]:
    nodes = (
        "vbn", "vcascn", "vbp", "vbp_aux", "vcascp", "tail", "foldp", "foldn",
        "o1", "o2", "n1", "n2", "outp", "outn", "vcmfb1", "vcmfb2",
        "cm1_d", "cm2_d", "tail_cm1", "tail_cm2",
    )
    vecs = [f"v({n})" for n in nodes] + ["i(vdd)"]
    for num, _d, _g, _s, pol, _key in schematic:
        sub = PFET if pol == "p" else NFET
        prefix = f"@m.xm{num}.m{sub}"
        vecs.extend([f"{prefix}[id]", f"{prefix}[vds]", f"{prefix}[vdsat]"])
    return list(nodes), vecs


def _parse_op_metrics(got: dict[str, float], schematic: tuple) -> dict:
    nodes = (
        "vbn", "vcascn", "vbp", "vbp_aux", "vcascp", "tail", "foldp", "foldn",
        "o1", "o2", "n1", "n2", "outp", "outn", "vcmfb1", "vcmfb2",
        "cm1_d", "cm2_d", "tail_cm1", "tail_cm2",
    )
    volts = {n: got[f"v({n})"] for n in nodes if f"v({n})" in got}
    i_ddq = -got["i(vdd)"]
    devices = []
    for num, _d, _g, _s, pol, _key in schematic:
        sub = PFET if pol == "p" else NFET
        prefix = f"@m.xm{num}.m{sub}"
        id_val = abs(got[f"{prefix}[id]"])
        vds = abs(got[f"{prefix}[vds]"])
        vdsat = abs(got[f"{prefix}[vdsat]"])
        devices.append({
            "num": num,
            "name": f"M{num}",
            "polarity": "pmos" if pol == "p" else "nmos",
            "id": id_val,
            "vds": vds,
            "vdsat": vdsat,
            "margin": vds - vdsat,
        })
    worst = min(devices, key=lambda r: r["margin"])
    return {
        "voltages": volts,
        "i_ddq": i_ddq,
        "p_ddq": 1.80 * i_ddq,
        "devices": devices,
        "worst_margin": worst["margin"],
        "worst_device": worst["name"],
    }


def _read_wrdata_two_complex(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.loadtxt(path)
    freqs = arr[:, 0]
    z1 = arr[:, 1] + 1j * arr[:, 2]
    z2 = arr[:, 4] + 1j * arr[:, 5]
    return freqs, z1, z2


def _ac_metrics(freqs: np.ndarray, h: np.ndarray) -> dict[str, float]:
    mag = np.abs(h)
    dc_gain = float(mag[0])
    dc_gain_db = 20.0 * math.log10(max(dc_gain, 1e-30))

    # Find first unity-gain downward crossing (|H| = 1) and match opamp_32t._pm_from_transfer.
    logm = np.log10(np.maximum(mag, 1e-30))
    gbw = float("nan")
    pm = float("nan")
    for k in range(len(freqs) - 1):
        if logm[k] >= 0.0 and logm[k + 1] < 0.0:
            t = (0.0 - logm[k]) / (logm[k + 1] - logm[k])
            logf = math.log10(freqs[k]) + t * (math.log10(freqs[k + 1]) - math.log10(freqs[k]))
            gbw = 10.0 ** logf
            h_u = (1.0 - t) * h[k] + t * h[k + 1]
            ang = math.degrees(cmath.phase(h_u))
            if ang > 45.0:
                ang -= 360.0
            pm = 180.0 + ang
            break
    return {"dc_gain": dc_gain, "gain_db": dc_gain_db, "gbw_hz": gbw, "pm_deg": pm}


def eval_bsim_op(design: dict, corner: str, schematic: tuple, ratios: dict,
                 width_vars: tuple[str, ...], tag: str = "op") -> dict:
    """Run BSIM4 .op only for ``design`` at ``corner``."""
    t0 = time.perf_counter()
    lines = [
        "Vdd vdd 0 1.8",
        "Vinp inp 0 0.9",
        "Vinn inn 0 0.9",
        "Vref1 vref1 0 0.85",
        "Vref2 vref2 0 0.90",
    ] + _core_netlist_lines(design, schematic, ratios, width_vars)
    _nodes, vecs = _op_print_vecs(schematic)
    body = header(corner) + "\n".join(lines) + "\n"
    an = ".control\nop\nsave " + " ".join(vecs) + "\nprint " + " ".join(vecs) + "\n.endc"
    out = run_deck(body, an, f"{tag}_{corner}")
    got = parse_print(out)
    res = _parse_op_metrics(got, schematic)
    res["elapsed_s"] = time.perf_counter() - t0
    return res


def eval_bsim_full(design: dict, corner: str, schematic: tuple, ratios: dict,
                   width_vars: tuple[str, ...], tag: str = "full") -> dict:
    """Run BSIM4 .op + 32-FET margins + DM AC + Noise + CMFB1 AC + CMFB2 AC in one deck."""
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    ac_dm_path = WORK / f"bsim_ac_dm_{tag}_{corner}.dat"
    ac_cm1_path = WORK / f"bsim_ac_cm1_{tag}_{corner}.dat"
    ac_cm2_path = WORK / f"bsim_ac_cm2_{tag}_{corner}.dat"
    noise_path = WORK / f"bsim_noise_{tag}_{corner}.dat"

    lines = [
        "Vdm vdm 0 0 ac 1",
        "Vcm vcm 0 0.9",
        "Einp inp vcm vdm 0 0.5",
        "Einn inn vcm vdm 0 -0.5",
        "Vdd vdd 0 1.8",
        "Vref1 vref1 0 0.85 ac 0",
        "Vref2 vref2 0 0.90 ac 0",
    ] + _core_netlist_lines(design, schematic, ratios, width_vars)
    _nodes, vecs = _op_print_vecs(schematic)
    ctrl = "\n".join([
        ".control",
        "set filetype=ascii",
        "op",
        "print " + " ".join(vecs),
        "ac dec 40 1 1e9",
        f"wrdata {ac_dm_path} v(outp) v(outn)",
        "noise v(outp, outn) Vdm dec 25 1 1e6",
        "setplot noise1",
        f"wrdata {noise_path} inoise_spectrum onoise_spectrum",
        "setplot noise2",
        "print inoise_total onoise_total",
        "alter Vdm ac 0",
        "alter Vref1 ac 1",
        "ac dec 40 1 1e9",
        f"wrdata {ac_cm1_path} v(o1) v(o2)",
        "alter Vref1 ac 0",
        "alter Vref2 ac 1",
        "ac dec 40 1 1e9",
        f"wrdata {ac_cm2_path} v(outp) v(outn)",
        ".endc",
    ])
    body = header(corner) + "\n".join(lines) + "\n"
    out = run_deck(body, ctrl, f"{tag}_{corner}")
    got = parse_print(out)
    res = _parse_op_metrics(got, schematic)

    f_dm, vp_dm, vn_dm = _read_wrdata_two_complex(ac_dm_path)
    dm = _ac_metrics(f_dm, vp_dm - vn_dm)

    f_c1, o1_c1, o2_c1 = _read_wrdata_two_complex(ac_cm1_path)
    t_cl1 = 0.5 * (o1_c1 + o2_c1)
    l_cm1 = t_cl1 / (1.0 - t_cl1)
    cm1 = _ac_metrics(f_c1, l_cm1)

    f_c2, op_c2, on_c2 = _read_wrdata_two_complex(ac_cm2_path)
    t_cl2 = 0.5 * (op_c2 + on_c2)
    l_cm2 = t_cl2 / (1.0 - t_cl2)
    cm2 = _ac_metrics(f_c2, l_cm2)

    narr = np.loadtxt(noise_path)
    nf = narr[:, 0]
    inoise_psd = narr[:, 1]
    trapz = getattr(np, "trapezoid", None) or np.trapz
    noise_rms = float(math.sqrt(max(0.0, float(trapz(inoise_psd, nf)))))
    if "inoise_total" in got and math.isfinite(got["inoise_total"]):
        noise_rms_ng = float(got["inoise_total"])
    else:
        noise_rms_ng = noise_rms

    res.update({
        "gain_db": dm["gain_db"],
        "dc_gain": dm["dc_gain"],
        "gbw_hz": dm["gbw_hz"],
        "dm_pm_deg": dm["pm_deg"],
        "cmfb1_pm_deg": cm1["pm_deg"],
        "cmfb2_pm_deg": cm2["pm_deg"],
        "cmfb1_ugbw_hz": cm1["gbw_hz"],
        "cmfb2_ugbw_hz": cm2["gbw_hz"],
        "noise_rms_v": noise_rms_ng,
        "noise_rms_trapz_v": noise_rms,
        "elapsed_s": time.perf_counter() - t0,
    })
    return res


def _settling_stats(t: np.ndarray, v: np.ndarray, t0: float, t1: float,
                    v_init: float, v_step: float) -> dict[str, float]:
    mask = (t >= t0) & (t <= t1)
    tt = t[mask] - t0
    vv = v[mask]
    v_final = v_init + v_step
    sign = 1.0 if v_step >= 0 else -1.0
    peak = float(np.max(sign * (vv - v_init)))
    overshoot_pct = max(0.0, (peak - abs(v_step)) / max(abs(v_step), 1e-12) * 100.0)
    err = np.abs(vv - v_final) / max(abs(v_step), 1e-12)

    def _settle(tol: float) -> float:
        bad = np.where(err > tol)[0]
        if len(bad) == 0:
            return 0.0
        last = int(bad[-1])
        if last >= len(tt) - 1:
            return float("inf")
        return float(tt[last + 1])

    return {
        "overshoot_pct": overshoot_pct,
        "settle_1pct_s": _settle(0.01),
        "settle_01pct_s": _settle(0.001),
        "final_err_mv": float((vv[-1] - v_final) * 1e3),
    }


def eval_bsim_step(design: dict, corner: str, schematic: tuple, ratios: dict,
                   width_vars: tuple[str, ...], tag: str = "step") -> dict:
    """Closed-loop unity-gain (beta=1) BSIM4 transient step (+/-100 mV, CL=5 pF)."""
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    tran_path = WORK / f"bsim_step_{tag}_{corner}.dat"
    lines = [
        "Vdd vdd 0 1.8",
        "Vcm vcm 0 0.9",
        "Vref1 vref1 0 0.85",
        "Vref2 vref2 0 0.90",
        "Vstep vstep 0 pwl(0 0 5n 0 5.2n 0.10 155n 0.10 155.2n 0 205n 0 205.2n -0.10 355n -0.10)",
        "E_vd vout_diff 0 outp outn 1.0",
        "R_vd vout_diff 0 1meg",
        "E_err err 0 vstep vout_diff 1.0",
        "R_err err 0 1meg",
        "E_inp inp vcm err 0 0.5",
        "E_inn inn vcm err 0 -0.5",
    ] + _core_netlist_lines(design, schematic, ratios, width_vars)
    ctrl = "\n".join([
        ".control",
        "set filetype=ascii",
        "op",
        "print v(outp) v(outn) v(o1) i(vdd)",
        "tran 0.2n 355n",
        f"wrdata {tran_path} v(outp) v(outn) v(vstep)",
        ".endc",
    ])
    body = header(corner) + "\n".join(lines) + "\n"
    out = run_deck(body, ctrl, f"{tag}_{corner}", timeout=180)
    got = parse_print(out)
    arr = np.loadtxt(tran_path)
    t = arr[:, 0]
    vout_p = arr[:, 1]
    vout_n = arr[:, 3]
    vdiff = vout_p - vout_n
    pos = _settling_stats(t, vdiff, 5.0e-9, 154.9e-9, 0.0, 0.10)
    neg = _settling_stats(t, vdiff, 205.0e-9, 354.9e-9, 0.0, -0.10)
    return {
        "op_outp": got.get("v(outp)", float("nan")),
        "op_outn": got.get("v(outn)", float("nan")),
        "op_o1": got.get("v(o1)", float("nan")),
        "pos_step": pos,
        "neg_step": neg,
        "worst_settle_1pct_ns": max(pos["settle_1pct_s"], neg["settle_1pct_s"]) * 1e9,
        "worst_settle_01pct_ns": max(pos["settle_01pct_s"], neg["settle_01pct_s"]) * 1e9,
        "worst_overshoot_pct": max(pos["overshoot_pct"], neg["overshoot_pct"]),
        "elapsed_s": time.perf_counter() - t0,
    }


def eval_bsim_pelgrom(design: dict, corner: str, schematic: tuple, ratios: dict,
                      width_vars: tuple[str, ...], dc_gain: float,
                      a_vt: float = 5.0e-9, l_m: float = 0.5e-6,
                      tag: str = "vos") -> dict:
    """Measure BSIM4 32-FET Pelgrom 3*sigma_Vos directly via 32 +/-dVth gate sweeps in 1 deck."""
    t0 = time.perf_counter()
    widths = _resolve_key_widths(design, ratios, width_vars)
    lines = [
        "Vdd vdd 0 1.8",
        "Vinp inp 0 0.9",
        "Vinn inn 0 0.9",
        "Vref1 vref1 0 0.85",
        "Vref2 vref2 0 0.90",
        f"Iref vdd vcascn {float(design['i_ref']):.8e}",
        f"Rcn vcascn vbn {float(design['r_cn']):.8e}",
        f"Rcp vbp_aux vcascp {float(design['r_cp']):.8e}",
        "Clp outp 0 5e-12",
        "Cln outn 0 5e-12",
        f"Rc1 o1 miller1 {float(design['r_c']):.8e}",
        f"Cc1 miller1 outp {float(design['c_c']):.8e}",
        f"Rc2 o2 miller2 {float(design['r_c']):.8e}",
        f"Cc2 miller2 outn {float(design['c_c']):.8e}",
        "Rcm1a vcmfb1 mc1a 3000.0",
        f"Ccm1a mc1a o1 {0.5 * float(design['c_cm']):.8e}",
        "Rcm1b vcmfb1 mc1b 3000.0",
        f"Ccm1b mc1b o2 {0.5 * float(design['c_cm']):.8e}",
        "Rcm2a vcmfb2 mc2a 3000.0",
        f"Ccm2a mc2a outp {0.5 * float(design['c_cm']):.8e}",
        "Rcm2b vcmfb2 mc2b 3000.0",
        f"Ccm2b mc2b outn {0.5 * float(design['c_cm']):.8e}",
    ]
    diff_devs = [row for row in schematic if row[0] in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)]
    for num, d, g, s, pol, key in diff_devs:
        src = "0" if s == "gnd" else s
        bulk = "vdd" if pol == "p" else "0"
        g_int = f"g_off_{num}"
        lines.append(f"Voff{num} {g_int} {g} dc 0")
        lines.append(device(f"M{num}", d, g_int, src, bulk, widths[key], pol == "p"))
    for num, d, g, s, pol, key in schematic:
        if num in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
            continue
        src = "0" if s == "gnd" else s
        bulk = "vdd" if pol == "p" else "0"
        lines.append(device(f"M{num}", d, g, src, bulk, widths[key], pol == "p"))

    ctrl = [".control"]
    steps: dict[int, float] = {}
    for num, *_ in diff_devs:
        h = 2e-8 if num in (1, 2, 4, 5, 10, 11) else 2e-6
        steps[num] = h
        ctrl.extend([
            f"alter Voff{num} dc {h}",
            "op",
            f"echo PELGROM_POS_{num}",
            "print v(outp) v(outn)",
            f"alter Voff{num} dc {-h}",
            "op",
            f"echo PELGROM_NEG_{num}",
            "print v(outp) v(outn)",
            f"alter Voff{num} dc 0",
        ])
    ctrl.append(".endc")
    out = run_deck(header(corner) + "\n".join(lines) + "\n", "\n".join(ctrl), f"{tag}_{corner}", timeout=120)

    sens_map: dict[int, float] = {}
    blocks = re.split(r"PELGROM_(POS|NEG)_(\d+)", out)
    # blocks: [prefix, sign1, num1, text1, sign2, num2, text2, ...]
    vals: dict[tuple[int, str], float] = {}
    for idx in range(1, len(blocks), 3):
        sign = blocks[idx]
        num = int(blocks[idx + 1])
        seg = blocks[idx + 2]
        parsed = parse_print(seg)
        vals[(num, sign)] = parsed["v(outp)"] - parsed["v(outn)"]
    for num, *_ in diff_devs:
        h = steps[num]
        sens_map[num] = (vals[(num, "POS")] - vals[(num, "NEG")]) / (2.0 * h)

    sigs = {num: a_vt / math.sqrt(widths[key] * l_m) for num, *_, key in diff_devs}
    vos_out_sigma = float(math.sqrt(sum((sens_map[num] * sigs[num]) ** 2 for num, *_ in diff_devs)))
    return {
        "vos_3sigma_v": 3.0 * vos_out_sigma / max(dc_gain, 1e-30),
        "elapsed_s": time.perf_counter() - t0,
    }
