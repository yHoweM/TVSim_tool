"""P59: multi-request QoS Pareto for D4/T8, D8/T8 and D8/T16.

P58 shows that D4/T8 dominates D4/T16 in the single-request model.  P59
validates the replacement three-point candidate set using the same service
contract as P57.  No new event anchors are generated.
"""
from __future__ import annotations

import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import MixedServiceScheduler
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service import (
    P49,
    P56,
    P58,
    load_service_inputs,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import (
    LOUT_MIXES,
    _compact,
    sweep_trace,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler import TPOT_LIMIT, TTFT_LIMIT
from model_validation.runners.tvsim2_qwen35.run_qwen35_tree_qos_pareto import _is_dominated

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto_v2/qwen35_tree_qos_pareto_v2_v1.json"
HARDWARE = (("d4t8", "d4", 8), ("d8t8", "d8", 8), ("d8t16", "d8", 16))


def _sample(p49: dict, p56: dict, p58: dict, d_mode: str, trees: int) -> dict:
    if trees == 16:
        return p49["anchors"][d_mode]["1024"]
    evidence = p56 if d_mode == "d8" else p58
    return evidence["new_anchors"][str(trees)]["1024"]


def main() -> None:
    p49 = json.loads(P49.read_text(encoding="utf-8"))
    p56 = json.loads(P56.read_text(encoding="utf-8"))
    p58 = json.loads(P58.read_text(encoding="utf-8"))
    scenarios = []
    for mix_name, louts in LOUT_MIXES.items():
        rows = []
        for hardware_name, d_mode, trees in HARDWARE:
            prefill_event, _, prefill_cost, decode_cost, p_static_w, d_static_w = load_service_inputs(
                d_mode, trees_per_core=trees
            )
            prefill_cycles = prefill_event["makespan_cycles_per_gdn_layer"]
            requests = sweep_trace(louts, 4, prefill_cycles)
            sample = _sample(p49, p56, p58, d_mode, trees)
            for policy_name, policy in (("p_only_fair", "p_only"), ("fixed_prefill", "fixed_pd")):
                result = MixedServiceScheduler(
                    requests,
                    policy,
                    prefill_cost,
                    decode_cost,
                    dram_bytes_per_cycle=prefill_event["dram_bytes_per_cycle"],
                    dram_policy="prefill_priority" if policy == "fixed_pd" else "fair",
                    p_static_power_w=p_static_w,
                    d_static_power_w=d_static_w,
                ).run()
                row = _compact(result)
                row.update({
                    "configuration": f"{hardware_name}_{policy_name}",
                    "d_hardware": hardware_name,
                    "d_cores": sample["sram_organization"]["core_count"],
                    "trees_per_d_core": trees,
                    "d_area_mm2": sample["area"]["total_mm2"],
                    "d_sram_banks": sample["sram_organization"]["total_banks"],
                })
                rows.append(row)
        for hardware_name, _, _ in HARDWARE:
            baseline = next(row for row in rows if row["configuration"] == f"{hardware_name}_p_only_fair")
            for row in (row for row in rows if row["d_hardware"] == hardware_name):
                row["qos"] = {
                    "p95_ttft_ratio_vs_same_hardware_p_only": row["p95_ttft_cycles"] / baseline["p95_ttft_cycles"],
                    "p95_tpot_ratio_vs_same_hardware_p_only": row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"],
                }
                row["qos"]["feasible"] = (
                    row["qos"]["p95_ttft_ratio_vs_same_hardware_p_only"] <= TTFT_LIMIT
                    and row["qos"]["p95_tpot_ratio_vs_same_hardware_p_only"] <= TPOT_LIMIT
                )
        feasible = [row for row in rows if row["qos"]["feasible"]]
        fixed = [row for row in feasible if row["configuration"].endswith("fixed_prefill")]
        scenarios.append({
            "scenario_id": f"{mix_name}_gap4p",
            "lout_mix": mix_name,
            "results": rows,
            "selection": {
                "feasible_configurations": [row["configuration"] for row in feasible],
                "lowest_energy_per_token": min(
                    feasible, key=lambda row: row["energy_per_output_token_j"]
                )["configuration"],
                "lowest_edp": min(feasible, key=lambda row: row["edp_j_s"])["configuration"],
                "highest_throughput": max(
                    feasible, key=lambda row: row["aggregate_output_tokens_per_second"]
                )["configuration"],
                "fixed_pd_area_energy_edp_throughput_pareto": [
                    row["configuration"] for row in fixed
                    if not any(_is_dominated(row, other) for other in fixed if other is not row)
                ],
            },
        })
        print(f"completed {mix_name}_gap4p: {scenarios[-1]['selection']}", flush=True)
    result = {
        "schema": "tvsim.qwen35_tree_qos_pareto_v2.v1",
        "scope": {
            "hardware": "D4/T8, D8/T8, D8/T16 with the same 8P and P49/P56/P58 event anchors",
            "matrix": "short/mixed/long Lout, gap=4 Prefill cycles, P-only and fixed PD with Prefill priority",
            "qos": "p95 TTFT <= 1.05x and p95 TPOT <= 1.10x of each configuration's same-hardware P-only",
            "pareto": "feasible fixed-PD rows are non-dominated jointly in D area, energy/token, EDP and throughput",
            "area": "D-side audited area only; not total SoC area",
        },
        "scenarios": scenarios,
        "summary": {
            "scenario_count": len(scenarios),
            "lowest_energy_selections": [scenario["selection"]["lowest_energy_per_token"] for scenario in scenarios],
            "lowest_edp_selections": [scenario["selection"]["lowest_edp"] for scenario in scenarios],
            "highest_throughput_selections": [scenario["selection"]["highest_throughput"] for scenario in scenarios],
            "pareto_selections": [
                scenario["selection"]["fixed_pd_area_energy_edp_throughput_pareto"]
                for scenario in scenarios
            ],
        },
        "limitations": [
            "Only the three post-P58 D hardware candidates and Prefill-priority fixed PD are compared",
            "No new event anchors or merged operation-level multi-request DAG is introduced",
            "QoS and arrival traces are synthetic; interpolation and fluid DRAM limitations remain",
            "D-side area excludes P cores, NoC, DMA, PHY, controller and P&R overhead",
            "All values are model proxies, not silicon measurements or physical signoff",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
