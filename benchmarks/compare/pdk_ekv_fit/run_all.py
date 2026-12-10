#!/usr/bin/env python3
"""One-command driver for the open-source PDK -> Zym EKV parity suite.

    bash benchmarks/compare/pdk_ekv_fit/setup_pdk.sh
    python3 benchmarks/compare/pdk_ekv_fit/run_all.py

Stages (each is idempotent and can be run alone):

    0  smoke check + unit-scale audit          (sample_pdk.py --smoke)
    1  BSIM4 ground truth                      (sample_pdk.py)
    2  differentiable EKV extraction           (extract_ekv.py)
    3  blind circuit parity + sign-off + timing (verify_circuits.py)
    4  physics-informed EKV residual: fit, audit, blind showdown (piml_ekv.py)

Results land in ``work/data/`` and the write-up is
``docs/compare/pdk-ekv-extraction-and-circuit-parity-2026-12.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import pdk_ekv as P


def stage(name: str, argv: list[str]) -> bool:
    print(f"\n=== {name} " + "=" * max(0, 60 - len(name)))
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable] + argv, cwd=str(P.HERE))
    print(f"--- {name} finished in {time.perf_counter() - t0:.1f} s "
          f"(exit {proc.returncode})")
    return proc.returncode == 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sample", action="store_true")
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--skip-piml", action="store_true")
    args = ap.parse_args(argv)

    P.ensure_dirs()
    pdk = P.load_pdk_choice()
    if not P.pdk_available(pdk):
        print("no PDK installed — run setup_pdk.sh first", file=sys.stderr)
        return 2
    print(f"PDK: {pdk.label}   ngspice: {P.ngspice_version()}")

    if not stage("stage 0/1: PDK smoke check + BSIM4 ground truth",
                 ["sample_pdk.py"] if not args.skip_sample else ["sample_pdk.py", "--smoke"]):
        return 1
    if not stage("stage 2: differentiable EKV extraction", ["extract_ekv.py"]):
        return 1
    argv3 = ["verify_circuits.py"] + (["--skip-timing"] if args.skip_timing else [])
    if not stage("stage 3: blind circuit parity, sign-off, timing", argv3):
        return 1
    if not args.skip_piml:
        if not stage("stage 4: PIML-EKV fit, audit, blind showdown",
                     ["piml_ekv.py", "--fit", "--audit", "--showdown"]):
            return 1

    summary = {
        "pdk": pdk.family,
        "ngspice": P.ngspice_version(),
        "cards": [r["tag"] for r in json.loads((P.DATA / "extraction_summary.json").read_text())],
    }
    (P.DATA / "run_all_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nall stages completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
