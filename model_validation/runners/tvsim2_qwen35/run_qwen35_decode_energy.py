"""P42: modeled Decode energy/EDP for audited P40 and P41 event cases."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_decode_energy import (
    DECODE_PHYSICAL_BANKS_PER_CORE,
    decode_compute_actions_per_core,
    decode_local_sram_traffic_per_core,
    evaluate_decode_energy,
)
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import build_qwen35_decode_graph
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs

P40 = Path("model_validation/evidence/tvsim2_qwen35/qwen35_decode_global/qwen35_decode_global_v1.json")
P41 = Path("model_validation/evidence/tvsim2_qwen35/qwen35_decode_workload_sweep/qwen35_decode_workload_sweep_v1.json")
OUTPUT = Path("model_validation/evidence/tvsim2_qwen35/qwen35_decode_energy/qwen35_decode_energy_v1.json")


def _compact(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "configuration": row["configuration"],
        "batch": row["batch"],
        "history_tokens": row["history_tokens"],
        "cycles": row["cycles"],
        "energy_j": row["energy_j"],
        "energy_per_batch_j": row["energy_per_batch_j"],
        "average_modeled_power_w": row["average_modeled_power_w"],
        "edp_j_s": row["edp_j_s"],
        "edp_per_batch_j_s": row["edp_per_batch_j_s"],
        "noc_energy_share": row["noc_energy_share"],
        "sram_leakage_energy_share": row["sram_leakage_energy_share"],
        "kv_transport_energy_j": row["kv_transport_energy_j"],
        "kv_transport_energy_share": row["kv_transport_energy_share"],
    }


def main() -> None:
    tagged_cases = [
        *(('P40', case) for case in json.loads(P40.read_text())["results"]),
        *(('P41', case) for case in json.loads(P41.read_text())["results"]),
    ]
    graphs: dict[tuple[int, int], list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    nominal = sensitivity_configs()["nominal"]
    for source, case in tagged_cases:
        key = (case["batch"], case["history_tokens"])
        if key not in graphs:
            graphs[key] = build_qwen35_decode_graph(batch=case["batch"], history_tokens=case["history_tokens"])
        graph = graphs[key]
        actions = decode_compute_actions_per_core(graph)
        traffic = decode_local_sram_traffic_per_core(graph)
        evaluated = evaluate_decode_energy(case, actions, traffic, nominal)
        evaluated["source_experiment"] = source
        evaluated["phase"] = case.get("phase", "decode_global")
        evaluated["output_tokens"] = case.get("output_tokens")
        rows.append(evaluated)
        print(
            f"{source} {case['configuration']:36s} E={evaluated['energy_j']:.6f} J "
            f"E/B={evaluated['energy_per_batch_j']:.6f} J EDP={evaluated['edp_j_s']:.6f} J*s",
            flush=True,
        )

    by_name = {row["configuration"]: row for row in rows}
    sensitivity_rows: list[dict[str, Any]] = []
    for scenario, config in sensitivity_configs().items():
        for source, case in tagged_cases:
            key = (case["batch"], case["history_tokens"])
            graph = graphs[key]
            evaluated = evaluate_decode_energy(
                case,
                decode_compute_actions_per_core(graph),
                decode_local_sram_traffic_per_core(graph),
                config,
            )
            sensitivity_rows.append(
                {
                    "scenario": scenario,
                    "source_experiment": source,
                    "configuration": case["configuration"],
                    "energy_j": evaluated["energy_j"],
                    "energy_per_batch_j": evaluated["energy_per_batch_j"],
                    "edp_j_s": evaluated["edp_j_s"],
                    "edp_per_batch_j_s": evaluated["edp_per_batch_j_s"],
                    "average_modeled_power_w": evaluated["average_modeled_power_w"],
                    "noc_energy_share": evaluated["noc_energy_share"],
                    "kv_transport_energy_share": evaluated["kv_transport_energy_share"],
                }
            )

    unicast = by_name["8p_unicast_64GBps"]
    broadcast = by_name["8p_broadcast_64GBps"]
    fast = by_name["8p_broadcast_128GBps"]
    fifo16 = by_name["8p_broadcast_64GBps_fifo16"]
    zero_leakage = {
        row["configuration"]: row
        for row in sensitivity_rows
        if row["scenario"] == "sram_leakage_0"
    }
    p40_8p = [row for row in rows if row["source_experiment"] == "P40" and row["core_count"] == 8]
    p41_first_l1024 = [
        row for row in rows
        if row["source_experiment"] == "P41"
        and row["phase"] == "first_cached_decode"
        and row["history_tokens"] == 1024
    ]
    p41_last = [row for row in rows if row["phase"] == "last_cached_decode"]
    first_b4 = by_name["first_b4_lin1024"]
    first_b8 = by_name["first_b8_lin1024"]
    last_b8 = by_name["last_b8_lin1024_lout1024"]
    best_p40_by_scenario = {}
    best_p41_by_scenario = {}
    first_l1024_names = {row["configuration"] for row in p41_first_l1024}
    for scenario in sensitivity_configs():
        candidates = [
            row for row in sensitivity_rows
            if row["scenario"] == scenario and row["source_experiment"] == "P40"
            and by_name[row["configuration"]]["core_count"] == 8
        ]
        best_p40_by_scenario[scenario] = min(candidates, key=lambda row: row["edp_j_s"])["configuration"]
        p41_candidates = [
            row for row in sensitivity_rows
            if row["scenario"] == scenario and row["configuration"] in first_l1024_names
        ]
        best_p41_by_scenario[scenario] = min(
            p41_candidates, key=lambda row: row["edp_per_batch_j_s"]
        )["configuration"]

    result = {
        "schema": "tvsim.qwen35_decode_energy.v1",
        "scope": {
            "input": "P40 five Decode global cases and P41 fifteen workload cases; actual event cycles and audited DRAM/NoC bytes",
            "metrics": "single-step modeled energy J, energy/batch J, average modeled power W, EDP=energy*Decode-step-time J*s",
            "compute": "FP8 linear/LM MAC, GDN recurrence proxy, FP32 state vector/SFU and explicit BF16 conv/control/norm/softmax/FFN proxies",
            "local_sram": "exact graph extra_port_traffic bytes, including online-softmax Oacc read/write",
            "physical_sram": f"{DECODE_PHYSICAL_BANKS_PER_CORE} inherited 64-KiB banks per P core for leakage; no unused-bank power gating assumed",
            "traffic_split": "body/LM weight, activation, GDN state, GQA KV, writes and five NoC groups are separately accounted",
            "single_core_rows": "one active core/one batch with full logical LM Head; multi-core rows use one batch per core",
            "time_unit": "cycles from event replay; seconds explicitly at 500 MHz; EDP uses one Decode step, not a full Lout average",
        },
        "results": rows,
        "sensitivity": sensitivity_rows,
        "summary": {
            "configurations": len(rows),
            "sensitivity_configurations": len(sensitivity_configs()),
            "p40_broadcast_energy_j": broadcast["energy_j"],
            "p40_unicast_energy_j": unicast["energy_j"],
            "p40_broadcast_energy_reduction_vs_unicast_percent": 100 * (1 - broadcast["energy_j"] / unicast["energy_j"]),
            "p40_broadcast_edp_reduction_vs_unicast_percent": 100 * (1 - broadcast["edp_j_s"] / unicast["edp_j_s"]),
            "p40_zero_leakage_broadcast_energy_reduction_percent": 100 * (
                1 - zero_leakage[broadcast["configuration"]]["energy_j"]
                / zero_leakage[unicast["configuration"]]["energy_j"]
            ),
            "p40_broadcast_128GBps_energy_j": fast["energy_j"],
            "p40_fifo16_energy_j": fifo16["energy_j"],
            "p40_fifo16_energy_increase_vs_fifo32_percent": 100 * (fifo16["energy_j"] / broadcast["energy_j"] - 1),
            "p40_best_8p_edp_configuration": min(p40_8p, key=lambda row: row["edp_j_s"])["configuration"],
            "p40_best_8p_edp_by_sensitivity": best_p40_by_scenario,
            "p41_first_lin1024": [_compact(row) for row in p41_first_l1024],
            "p41_last_decode_endpoints": [_compact(row) for row in p41_last],
            "p41_best_first_lin1024_per_batch_edp_configuration": min(
                p41_first_l1024, key=lambda row: row["edp_per_batch_j_s"]
            )["configuration"],
            "p41_best_first_lin1024_per_batch_edp_by_sensitivity": best_p41_by_scenario,
            "p41_b4_per_batch_edp_reduction_vs_b8_percent": 100 * (
                1 - first_b4["edp_per_batch_j_s"] / first_b8["edp_per_batch_j_s"]
            ),
            "p41_b8_energy_per_batch_reduction_vs_b4_percent": 100 * (
                1 - first_b8["energy_per_batch_j"] / first_b4["energy_per_batch_j"]
            ),
            "p41_b8_first_to_last_energy_growth_percent": 100 * (last_b8["energy_j"] / first_b8["energy_j"] - 1),
            "p41_b8_first_to_last_edp_growth_percent": 100 * (last_b8["edp_j_s"] / first_b8["edp_j_s"] - 1),
            "p41_b8_first_to_last_kv_transport_energy_growth_percent": 100 * (
                last_b8["kv_transport_energy_j"] / first_b8["kv_transport_energy_j"] - 1
            ),
            "p41_b8_first_kv_transport_energy_share": first_b8["kv_transport_energy_share"],
            "p41_b8_last_kv_transport_energy_share": last_b8["kv_transport_energy_share"],
        },
        "sources": {
            "cycles_traffic": "P40/P41 audited global event evidence; Oacc local port traffic is included before energy evaluation",
            "coefficients": "P39 PrefillEnergyConfig: estimated 7nm FP8/GDN proxies, user-provided BF16, CACTI7 SRAM, 3D DRAM and synthetic NoC",
            "physical_banks": "P38/P39 full-H 67-bank P-core candidate; Decode does not assume power-gating the four unused banks",
        },
        "limitations": [
            "Modeled action energy is not measured silicon power; absolute values depend on the P39 sensitivity coefficients",
            "GDN conv/control/norm and mixed-precision recurrence action counts are explicit algorithmic proxies, not production-kernel measurements",
            "NoC upstream multicast/hops, PHY, clock, DMA control, compute/NoC leakage and DRAM background/refresh are excluded",
            "Sixty-seven banks are used for leakage even though Decode uses fewer banks dynamically; no bank-gating saving is claimed",
            "Endpoint rows do not provide full-Lout energy or average TPOT; global vocab reduction, sampling and mixed service remain open",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
