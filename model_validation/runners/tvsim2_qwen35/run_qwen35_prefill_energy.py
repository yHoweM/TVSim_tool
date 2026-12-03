"""P39: evaluate modeled full-Prefill energy and EDP from audited P38 cases."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import (
    compute_actions_per_core,
    evaluate_prefill_energy,
    local_sram_traffic_per_core,
    sensitivity_configs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import build_qwen35_prefill_graph

P38 = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_global/"
    "qwen35_prefill_global_v1.json"
)
OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/"
    "qwen35_prefill_energy_v1.json"
)


def main() -> None:
    p38 = json.loads(P38.read_text())
    actions: dict[str, dict[str, int]] = {}
    traffic: dict[str, dict[str, int]] = {}
    for mode in ("full_h", "stream_downacc"):
        graph = build_qwen35_prefill_graph(vector_lanes=256, ffn_mode=mode)
        actions[mode] = compute_actions_per_core(graph)
        traffic[mode] = local_sram_traffic_per_core(graph)

    nominal = sensitivity_configs()["nominal"]
    rows = [
        evaluate_prefill_energy(case, actions[case["ffn_mode"]], traffic[case["ffn_mode"]], nominal)
        for case in p38["results"]
    ]
    by_name = {row["configuration"]: row for row in rows}
    unicast = by_name["8p_full_h_unicast_64GBps"]
    broadcast = by_name["8p_full_h_broadcast_64GBps"]
    dual = by_name["8p_full_h_broadcast_64GBps_2group"]
    stream = by_name["8p_stream_downacc_broadcast_64GBps"]

    sensitivity_rows: list[dict[str, Any]] = []
    for scenario, config in sensitivity_configs().items():
        for case in p38["results"]:
            evaluated = evaluate_prefill_energy(
                case,
                actions[case["ffn_mode"]],
                traffic[case["ffn_mode"]],
                config,
            )
            sensitivity_rows.append(
                {
                    "scenario": scenario,
                    "configuration": case["configuration"],
                    "energy_j": evaluated["energy_j"],
                    "edp_j_s": evaluated["edp_j_s"],
                    "average_modeled_power_w": evaluated["average_modeled_power_w"],
                    "noc_energy_share": evaluated["noc_energy_share"],
                }
            )

    zero_leakage = {
        row["configuration"]: row
        for row in sensitivity_rows
        if row["scenario"] == "sram_leakage_0"
    }

    result = {
        "schema": "tvsim.qwen35_prefill_energy.v1",
        "scope": {
            "input": "P38 audited cycles, core counts, DRAM/NoC bytes and physical bank counts; P38 graph compute/local-SRAM actions",
            "metrics": "modeled energy J, energy/batch J, average modeled power W, EDP=energy*first-token-time J*s",
            "sram_dynamic": "64 KiB, 1024-bit bank CACTI7 caliber: 0.064527 pJ/B read and 0.112762 pJ/B write",
            "sram_leakage": "5.5983 mW per 64-KiB bank, integrated over actual modeled first-token time",
            "dram": "5.28 pJ/B read/write nominal; 7.04 pJ/B sensitivity",
            "noc": "8 pJ/B per NoC leaf byte, synthetic estimate; 4/16 pJ/B sensitivity; multicast upstream hops excluded",
            "compute": "FP8 MAC 0.22 pJ nominal with 0.17/0.26 sensitivity; GDN recurrence uses the same uncalibrated nominal proxy",
            "gdn_vector": "FP32 op 0.5 pJ and exp 2 pJ nominal; 1/4 pJ sensitivity",
            "bf16_vector": "add 0.11, mul 0.21, compare 0.067, exp/recip 1.05 pJ/op; narrow conversion 0.2 pJ/op proxy",
            "single_core_rows": "one active core/one batch; eight-core rows represent eight batches; energy/batch normalizes active cores",
        },
        "results": rows,
        "sensitivity": sensitivity_rows,
        "summary": {
            "broadcast_energy_j": broadcast["energy_j"],
            "unicast_energy_j": unicast["energy_j"],
            "broadcast_energy_reduction_vs_unicast_percent": 100 * (1 - broadcast["energy_j"] / unicast["energy_j"]),
            "broadcast_edp_reduction_vs_unicast_percent": 100 * (1 - broadcast["edp_j_s"] / unicast["edp_j_s"]),
            "full_h_energy_reduction_vs_stream_percent": 100 * (1 - broadcast["energy_j"] / stream["energy_j"]),
            "full_h_edp_reduction_vs_stream_percent": 100 * (1 - broadcast["edp_j_s"] / stream["edp_j_s"]),
            "dual_group_energy_reduction_vs_single_group_percent": 100 * (1 - dual["energy_j"] / broadcast["energy_j"]),
            "dual_group_edp_reduction_vs_single_group_percent": 100 * (1 - dual["edp_j_s"] / broadcast["edp_j_s"]),
            "zero_leakage_broadcast_energy_reduction_percent": 100 * (
                1
                - zero_leakage[broadcast["configuration"]]["energy_j"]
                / zero_leakage[unicast["configuration"]]["energy_j"]
            ),
            "zero_leakage_full_h_energy_reduction_percent": 100 * (
                1
                - zero_leakage[broadcast["configuration"]]["energy_j"]
                / zero_leakage[stream["configuration"]]["energy_j"]
            ),
            "zero_leakage_dual_group_energy_reduction_percent": 100 * (
                1
                - zero_leakage[dual["configuration"]]["energy_j"]
                / zero_leakage[broadcast["configuration"]]["energy_j"]
            ),
            "best_8p_edp_configuration": min(
                (row for row in rows if row["core_count"] == 8),
                key=lambda row: row["edp_j_s"],
            )["configuration"],
            "best_per_batch_edp_configuration": min(rows, key=lambda row: row["edp_per_batch_j_s"])["configuration"],
            "broadcast_noc_share": broadcast["noc_energy_share"],
            "unicast_noc_share": unicast["noc_energy_share"],
            "full_h_sram_dynamic_j": broadcast["breakdown_j"]["sram_read"] + broadcast["breakdown_j"]["sram_write"],
            "stream_sram_dynamic_j": stream["breakdown_j"]["sram_read"] + stream["breakdown_j"]["sram_write"],
        },
        "sources": {
            "fp8_precision": "tvsim_core/inputs/precision.py; estimated 7nm E4M3/BF16 MAC, not silicon measurement",
            "dram": "tvsim_core/inputs/hardware_config/dram3d_stack.json energy; VLSI23 0.66-pJ/bit low-end design point",
            "noc": "tvsim_core/inputs/hardware_config/dram3d_stack_pd.json noc_pj_per_byte; synthetic pending calibration",
            "sram_dynamic_leakage": "64-KiB 1024-bit CACTI7 bank record retained from the physical-bank calibration; not the 128-KiB local macro coefficient",
            "fp32_vector": "tvsim_core/inputs/hardware_config/dram3d_stack_pd.json vector_op_pj_per_op; literature-anchored node-scaled estimate",
            "bf16": "user-provided 7nm arithmetic coefficients; narrow conversion remains a proxy",
        },
        "limitations": [
            "This is modeled energy, not measured chip power; absolute values are only as credible as the action coefficients",
            "NoC leaf energy uses a synthetic 8-pJ/B coefficient and is material but not dominant at nominal; upstream multicast tree/hop energy is excluded",
            "GDN FP32/reference-kernel arithmetic and mixed-precision SA energy are not calibrated; sensitivity does not prove numerical correctness",
            "DMA control, PHY, clock tree, register file, compute/NoC leakage and DRAM background/refresh power are excluded",
            "P38 GQA/FFN macro actions and conservative local-port traffic are used; this is not RTL or production-kernel energy",
            "EDP uses first-token Prefill time, not TPOT or a full generated sequence; average modeled power is not a thermal signoff result",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(
            f"{row['configuration']:43s} E={row['energy_j']:10.3f} J "
            f"P={row['average_modeled_power_w']:9.2f} W EDP={row['edp_j_s']:10.3f} J*s "
            f"NoC={100 * row['noc_energy_share']:5.1f}%"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
