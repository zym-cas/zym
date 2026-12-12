"""One-command reproduction runner for Batch O1 (Verification + Global Opt + BSIM4 Sign-Off)."""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import opamp_32t  # noqa: E402
import optimize_opamp  # noqa: E402


def main() -> None:
    audit = opamp_32t.run_verify()
    assert audit["unique_templates"] == 2
    assert audit["cold_random_30"]["converged"] >= 27

    res = optimize_opamp.run_pipeline()
    winner = res["stage3"]["winner"]
    assert winner["feasible"], "Final BSIM4 sign-off design is not feasible across TT/FF/SS!"

    print("\n=== Batch O1 Final BSIM4 Sign-Off Scorecard ===")
    print(f"Nominal TT P_ddq      : {res['nominal']['bsim_corners']['tt']['p_ddq']*1e3:.3f} mW")
    print(f"Local-Only TT P_ddq   : {res['local_only_bsim']['bsim_corners']['tt']['p_ddq']*1e3:.3f} mW")
    print(f"Signed-Off TT P_ddq   : {winner['tt_p_ddq']*1e3:.3f} mW")
    for c in ("tt", "ff", "ss"):
        m = winner["bsim_corners"][c]
        s = res["stage3"]["step_response"][c]
        print(
            f"  [{c.upper()}] P={m['p_ddq']*1e3:.3f}mW Gain={m['gain_db']:.2f}dB "
            f"GBW={m['gbw_hz']*1e-6:.2f}MHz PM={m['dm_pm_deg']:.1f}deg "
            f"CM1={m['cmfb1_pm_deg']:.1f}deg CM2={m['cmfb2_pm_deg']:.1f}deg "
            f"Noise={m['noise_rms_v']*1e6:.2f}uV 3sVos={m['vos_3sigma_v']*1e3:.2f}mV "
            f"MinMarg={m['worst_margin']*1e3:+.1f}mV ({m['worst_device']}) "
            f"Step1%={s['worst_settle_1pct_ns']:.1f}ns OS={s['worst_overshoot_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
