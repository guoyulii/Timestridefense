#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from timeguard_metrics import timeguard_fder, fotr_v2_sample_detection_from_npz


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final_results", required=True)
    p.add_argument("--attack_npz", default=None)
    p.add_argument("--clean_npz", default=None)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    src = Path(args.final_results)
    with open(src, "r") as f:
        d = json.load(f)

    tg = timeguard_fder(
        mae_c_undefended=d["raw_clean_mae"],
        mae_p_undefended=d["raw_attack_mae"],
        mae_c_defended=d["defended_clean_mae"],
        mae_p_defended=d["defended_attack_mae"],
    )

    out = {
        "TimeGuard_main_metrics": tg,
    }

    if args.attack_npz and args.clean_npz:
        out["TimeGuard_inference_metrics"] = fotr_v2_sample_detection_from_npz(
            args.attack_npz, args.clean_npz
        )

    out_path = Path(args.output) if args.output else src.with_name("timeguard_metrics.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
