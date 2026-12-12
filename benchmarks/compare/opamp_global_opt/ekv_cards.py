"""Sky130 ``01v8`` SVT cards for the 32-transistor op-amp.

Loads the **JSON** EKV cards produced by ``pdk_ekv_fit/extract_ekv.py``
(``work/data/ekv_{n,p}_{tt,ff,ss}_analog.json``). Those files store the fitted
parameters directly, with ``vto`` already a **positive magnitude** - which is
exactly what ``add_ekv_mos(pmos=True, vto=...)`` expects, because the extension
applies the polarity sign itself.

(The generated ``work/extracted_ekv.lib`` is a SPICE deck, and SPICE convention
requires a *negative* ``VTO`` for PMOS there. Reading the ``.lib`` and feeding it
to ``add_ekv_mos`` therefore double-negates the threshold; the JSON is the
authoritative source for the Python API.)

The card is geometry-scaled through ``W/L``, so one card per ``(corner,
polarity)`` serves all 32 devices.
"""

from __future__ import annotations

import json
import pathlib

WORK = pathlib.Path(__file__).resolve().parent.parent / "pdk_ekv_fit" / "work"
DATA = WORK / "data"

CORNERS = ("tt", "ff", "ss")
POLARITIES = ("n", "p")

#: Drawn channel length, in metres. Every length is SI.
L_M = 0.5e-6

#: JSON parameter key -> `add_ekv_mos` keyword. The JSON already uses the
#: fitter's internal names, so this is nearly the identity.
KWARG = {
    "kp": "kp", "vto": "vto", "n": "n", "lam": "lambda_expr",
    "cox": "cox", "cgso": "cgso", "cgdo": "cgdo", "cgbo": "cgbo",
    "cbd": "cbd", "cbs": "cbs", "pb": "pb", "mj": "mj", "kf": "kf",
    "af": "af", "dibl": "dibl", "theta": "theta",
    "lambda_clm": "lambda_clm", "v_clm": "v_clm", "ntnoi": "ntnoi",
    "n0": "n0", "ucrit": "ucrit", "dl": "dl", "dlc": "dlc",
    "gamma": "gamma", "phi": "phi",
}


def load_cards() -> dict[tuple[str, str], dict]:
    """``{(corner, "n"|"p"): {param: value}}`` from the JSON fit results."""
    cards: dict[tuple[str, str], dict] = {}
    for corner in CORNERS:
        for pol in POLARITIES:
            path = DATA / f"ekv_{pol}_{corner}_analog.json"
            if not path.exists():
                raise SystemExit(f"missing EKV card {path}")
            params = dict(json.loads(path.read_text())["params"])
            # `vto` is a positive magnitude in the JSON; assert that, since
            # feeding a negative value would silently invert the device.
            if params["vto"] < 0.0:
                raise SystemExit(f"{path}: vto must be a positive magnitude")
            cards[(corner, pol)] = params
    return cards


def device_kwargs(card: dict, width_expr, ef: float | None = None) -> dict:
    """``add_ekv_mos`` keyword arguments for one device of this card.

    ``width_expr`` may be a Zym ``Expr``/``Symbol`` so the optimizer can drive
    geometry symbolically and still get exact adjoints.
    """
    kw: dict = {"w": width_expr, "l": L_M}
    for key, kwarg in KWARG.items():
        if key in card:
            kw[kwarg] = float(card[key])
    kw["ef"] = float(card.get("ef", 1.0) if ef is None else ef)
    return kw
