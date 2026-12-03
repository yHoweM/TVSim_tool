"""P53: QoS-threshold sensitivity derived from the P52 scheduling results.

No new scheduling or timing model is introduced.  The same 21 policy runs are
re-evaluated under a 6x5 TTFT/TPOT threshold grid to locate selection changes.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P52 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_qos_scheduler/qwen35_qos_scheduler_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_qos_sensitivity/qwen35_qos_sensitivity_v1.json"
TTFT_THRESHOLDS = (1.00, 1.05, 1.25, 1.50, 1.60, 1.80)
TPOT_THRESHOLDS = (1.00, 1.05, 1.10, 1.25, 1.50)


def select_feasible(rows: list[dict], ttft_limit: float, tpot_limit: float) -> dict:
    feasible = [
        row for row in rows
        if row["qos"]["p95_ttft_ratio_vs_p_only"] <= ttft_limit
        and row["qos"]["p95_tpot_ratio_vs_p_only"] <= tpot_limit
    ]
    return {
        "feasible_configurations": [row["configuration"] for row in feasible],
        "lowest_energy_per_token": min(
            feasible, key=lambda row: row["energy_per_output_token_j"]
        )["configuration"] if feasible else None,
        "highest_throughput": max(
            feasible, key=lambda row: row["aggregate_output_tokens_per_second"]
        )["configuration"] if feasible else None,
        "lowest_p95_tpot": min(
            feasible, key=lambda row: row["p95_tpot_cycles"]
        )["configuration"] if feasible else None,
    }


def main() -> None:
    source = json.loads(P52.read_text(encoding="utf-8"))
    scenarios = []
    for source_scenario in source["scenarios"]:
        rows = source_scenario["results"]
        cells = []
        for ttft_limit in TTFT_THRESHOLDS:
            for tpot_limit in TPOT_THRESHOLDS:
                selection = select_feasible(rows, ttft_limit, tpot_limit)
                cells.append({
                    "ttft_limit": ttft_limit,
                    "tpot_limit": tpot_limit,
                    **selection,
                })
        scenarios.append({
            "scenario_id": source_scenario["scenario_id"],
            "cells": cells,
            "selection_counts": {
                objective: {
                    name: sum(cell[objective] == name for cell in cells)
                    for name in sorted({row["configuration"] for row in rows})
                }
                for objective in ("lowest_energy_per_token", "highest_throughput", "lowest_p95_tpot")
            },
        })
    result = {
        "schema": "tvsim.qwen35_qos_sensitivity.v1",
        "scope": {
            "source": "P52 three scenarios and seven configurations; no new event replay",
            "grid": "TTFT limits=1.00/1.05/1.25/1.50/1.60/1.80 and TPOT limits=1.00/1.05/1.10/1.25/1.50, all relative to same-trace P-only",
            "selection": "filter by both p95 ratios, then minimize energy/token or maximize finite-trace throughput or minimize p95 TPOT",
            "p52_anchor": "the cell TTFT=1.05, TPOT=1.10 must reproduce P52 selections",
        },
        "scenarios": scenarios,
        "summary": {
            "scenario_count": len(scenarios),
            "cells_per_scenario": len(TTFT_THRESHOLDS) * len(TPOT_THRESHOLDS),
            "total_cells": len(scenarios) * len(TTFT_THRESHOLDS) * len(TPOT_THRESHOLDS),
        },
        "limitations": [
            "This is threshold post-processing of P52 model results, not additional scheduling coverage or new event evidence",
            "The threshold grid remains synthetic and does not represent a measured SLA or production arrival distribution",
            "Selection changes inside a threshold interval are only known at the six by five sampled points",
            "All P52 fluid-DRAM, known-Lout guard, workload, idle-power and proxy limitations remain",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for scenario in scenarios:
        print(f"{scenario['scenario_id']}: {json.dumps(scenario['selection_counts'], ensure_ascii=False)}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
