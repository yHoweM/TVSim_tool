#!/usr/bin/env python3
"""Compare TVSim PE timing with SCALE-Sim v2.0.2 on weight-stationary GEMMs.

Mirrors ``run_scalesim_os_validation.py`` but exercises the weight-stationary
dataflow.  Weights are stationary in the array (rows hold K, cols hold N); M
streams in time and is not tiled.  This provides an independent cross-dataflow
cross-check of the output-stationary agreement, confirming TVSim's tile lowering
and cycle accounting are not artifacts of a single dataflow.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(ROOT))

from model_validation.runners.tvsim1_wan.scalesim_adapter import run_scalesim_direct
from tvsim_core.lowering.gemm import lower_weight_stationary_gemm


SHAPES = tuple(
    (m, n, k)
    for m in (16, 32, 48, 64, 80, 128, 160)
    for n, k in ((16, 32), (32, 64), (64, 96), (80, 128), (96, 48), (128, 64))
)
ARRAY_SIZES = (16, 32, 64, 128)


def main() -> None:
    rows = []
    for array in ARRAY_SIZES:
        for index, (m, n, k) in enumerate(SHAPES):
            tiles = lower_weight_stationary_gemm(
                f"a{array}_shape{index}", m, n, k, array, array
            )
            tvsim_cycles = sum(tile.total_cycles for tile in tiles)
            scalesim_cycles = run_scalesim_direct(
                m, n, k, array, array, dataflow="ws"
            )
            ape = abs(tvsim_cycles - scalesim_cycles) / scalesim_cycles * 100.0
            rows.append(
                {
                    "array": array,
                    "m": m,
                    "n": n,
                    "k": k,
                    "tvsim_cycles": tvsim_cycles,
                    "scalesim_cycles": scalesim_cycles,
                    "ape_percent": ape,
                }
            )
            print(
                f"array={array}x{array} M={m} N={n} K={k} APE={ape:.3f}%",
                flush=True,
            )

    def stats(subset: list[dict]) -> dict:
        apes = sorted(r["ape_percent"] for r in subset)
        return {
            "n": len(subset),
            "mape_percent": sum(apes) / len(apes),
            "p90_ape_percent": apes[math.ceil(0.9 * len(apes)) - 1],
            "max_ape_percent": apes[-1],
        }

    mape = sum(row["ape_percent"] for row in rows) / len(rows)
    p90 = sorted(row["ape_percent"] for row in rows)[math.ceil(0.9 * len(rows)) - 1]
    per_array = {
        str(a): stats([r for r in rows if r["array"] == a]) for a in ARRAY_SIZES
    }
    result = {
        "evidence_status": "component_agreement_not_silicon_validation",
        "scalesim_version": "2.0.2",
        "dataflow": "weight_stationary",
        "arrays": list(ARRAY_SIZES),
        "shapes_per_array": len(SHAPES),
        "n": len(rows),
        "mape_percent": mape,
        "p90_ape_percent": p90,
        "passes_mape_5_percent": mape <= 5.0,
        "per_array": per_array,
        "rows": rows,
    }
    evidence_dir = ROOT / "model_validation" / "evidence" / "tvsim_core"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "scalesim_differential_ws.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    lines = [
        "# TVSim–SCALE-Sim component agreement (weight-stationary)",
        "",
        "- SCALE-Sim version: 2.0.2",
        "- Evidence scope: weight-stationary PE timing agreement; not GPU/silicon validation.",
        f"- Array sizes: {', '.join(f'{a}x{a}' for a in ARRAY_SIZES)}",
        f"- Shapes per array: {len(SHAPES)}; total cases: {len(rows)}",
        f"- MAPE: {mape:.3f}%",
        f"- p90 APE: {p90:.3f}%",
        f"- 5% gate: {'PASS' if result['passes_mape_5_percent'] else 'FAIL'}",
        "",
        "| Array | Cases | MAPE | p90 APE | Max APE |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {a}x{a} | {per_array[str(a)]['n']} | {per_array[str(a)]['mape_percent']:.3f}% | "
        f"{per_array[str(a)]['p90_ape_percent']:.3f}% | {per_array[str(a)]['max_ape_percent']:.3f}% |"
        for a in ARRAY_SIZES
    )
    for a in ARRAY_SIZES:
        lines.extend(
            [
                "",
                f"## {a}x{a} array",
                "",
                "| M | N | K | TVSim cycles | SCALE-Sim cycles | APE |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        lines.extend(
            f"| {row['m']} | {row['n']} | {row['k']} | {row['tvsim_cycles']} | "
            f"{row['scalesim_cycles']} | {row['ape_percent']:.3f}% |"
            for row in rows
            if row["array"] == a
        )
    (evidence_dir / "scalesim_differential_ws.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
