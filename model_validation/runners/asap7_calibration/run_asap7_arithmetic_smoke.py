#!/usr/bin/env python3
"""Run small integer arithmetic probes through the project-local ASAP7 flow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.area.asap7 import ASAP7Config, DEFAULT_YOSYS, run_asap7_synthesis

RTL_DIR = Path(__file__).resolve().parent / "rtl"
PROBES = ("add16", "mul8", "mac8")
OUT_DIR = ROOT / "model_validation" / "evidence" / "asap7" / "arithmetic_smoke"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=(*PROBES, "all"), default="all")
    parser.add_argument("--workdir", type=Path, default=OUT_DIR)
    parser.add_argument("--yosys", type=Path, default=DEFAULT_YOSYS)
    args = parser.parse_args()

    selected = PROBES if args.probe == "all" else (args.probe,)
    results = []
    for probe in selected:
        result = run_asap7_synthesis(
            [RTL_DIR / f"{probe}.v"], probe, args.workdir / probe, yosys=args.yosys
        )
        results.append(result)
        print(
            f"{probe}: {result['cell_count']} cells, "
            f"{result['area_um2']:.6f} um2, {result['area_mm2']:.9f} mm2"
        )

    payload = {
        "schema": "tvsim.asap7.arithmetic_smoke.v1",
        "purpose": "Toolchain integration and area-report validation, not FP8/BF16 operator calibration",
        "config": {"corner": "TT", "vt": "RVT", "voltage_v": 0.70},
        "results": results,
        "limitations": [
            "Integer add/multiply probes only; no FP8 or BF16 numerical claim",
            "Post-synthesis cell area only; no placement, routing, timing or power signoff",
        ],
    }
    args.workdir.mkdir(parents=True, exist_ok=True)
    output = args.workdir / "asap7_arithmetic_smoke.json"
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
