"""P55: D4/D8 fixed-PD multi-request QoS and energy/area comparison.

P54 establishes single-request full-Lout winners.  P55 reuses the same P49
anchors in the P52 service model to test whether D8 remains the energy/EDP
choice and whether D4 remains an area-sensitive feasible alternative.
"""
from __future__ import annotations

import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import MixedServiceScheduler
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service import load_service_inputs
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import (
    LOUT_MIXES,
    _compact,
    sweep_trace,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler import TPOT_LIMIT, TTFT_LIMIT

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_qos_dse/qwen35_dcore_qos_dse_v1.json"
HARDWARE = ("d4", "d8")
POLICIES = (
    ("p_only_fair", "p_only", "fair"),
    ("fixed_fair", "fixed_pd", "fair"),
    ("fixed_prefill", "fixed_pd", "prefill_priority"),
)


def main() -> None:
    scenarios = []
    for mix_name, louts in LOUT_MIXES.items():
        rows = []
        for hardware in HARDWARE:
            prefill_event, sequence, prefill_cost, decode_cost, p_static_w, d_static_w = load_service_inputs(hardware)
            prefill_cycles = prefill_event["makespan_cycles_per_gdn_layer"]
            requests = sweep_trace(louts, 4, prefill_cycles)
            sample = sequence["anchors"][hardware]["1024"]
            for policy_name, policy, dram_policy in POLICIES:
                result = MixedServiceScheduler(
                    requests,
                    policy,
                    prefill_cost,
                    decode_cost,
                    dram_bytes_per_cycle=prefill_event["dram_bytes_per_cycle"],
                    dram_policy=dram_policy,
                    p_static_power_w=p_static_w,
                    d_static_power_w=d_static_w,
                ).run()
                row = _compact(result)
                row.update({
                    "configuration": f"{hardware}_{policy_name}",
                    "d_hardware": hardware,
                    "d_area_mm2": sample["area"]["total_mm2"],
                    "d_sram_banks": sample["sram_organization"]["total_banks"],
                    "d_static_power_w": d_static_w,
                })
                rows.append(row)
        for hardware in HARDWARE:
            baseline = next(
                row for row in rows
                if row["configuration"] == f"{hardware}_p_only_fair"
            )
            for row in (row for row in rows if row["d_hardware"] == hardware):
                row["qos"] = {
                    "p95_ttft_ratio_vs_same_hardware_p_only": row["p95_ttft_cycles"] / baseline["p95_ttft_cycles"],
                    "p95_tpot_ratio_vs_same_hardware_p_only": row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"],
                }
                row["qos"]["feasible"] = (
                    row["qos"]["p95_ttft_ratio_vs_same_hardware_p_only"] <= TTFT_LIMIT
                    and row["qos"]["p95_tpot_ratio_vs_same_hardware_p_only"] <= TPOT_LIMIT
                )
        feasible = [row for row in rows if row["qos"]["feasible"]]
        scenarios.append({
            "scenario_id": f"{mix_name}_gap4p",
            "lout_mix": mix_name,
            "results": rows,
            "selection": {
                "feasible_configurations": [row["configuration"] for row in feasible],
                "lowest_energy_per_token": min(
                    feasible, key=lambda row: row["energy_per_output_token_j"]
                )["configuration"] if feasible else None,
                "lowest_edp": min(feasible, key=lambda row: row["edp_j_s"])["configuration"] if feasible else None,
                "highest_throughput": max(
                    feasible, key=lambda row: row["aggregate_output_tokens_per_second"]
                )["configuration"] if feasible else None,
            },
        })
        print(f"completed {mix_name}_gap4p: {scenarios[-1]['selection']}", flush=True)
    result = {
        "schema": "tvsim.qwen35_dcore_qos_dse.v1",
        "scope": {
            "hardware": "same 8P with D4 or D8, 16 trees per D core; D4/D8 P49 anchors and audited D-side area",
            "matrix": "short/mixed/long Lout, gap=4 Prefill cycles, D4/D8 x P-only/fixed-fair/fixed-Prefill-priority",
            "qos": "p95 TTFT <= 1.05x and p95 TPOT <= 1.10x of the same-D-hardware P-only baseline",
            "accounting": "P50-P52 token/phase service model and full-timeline P/D static leakage; no new event anchors",
            "area": "D-side audited area only; excludes P cores, NoC, DMA, PHY, controller and P&R overhead",
        },
        "scenarios": scenarios,
        "summary": {
            "scenario_count": len(scenarios),
            "lowest_energy_selections": [scenario["selection"]["lowest_energy_per_token"] for scenario in scenarios],
            "lowest_edp_selections": [scenario["selection"]["lowest_edp"] for scenario in scenarios],
            "highest_throughput_selections": [scenario["selection"]["highest_throughput"] for scenario in scenarios],
        },
        "limitations": [
            "Only D4/D8 and fixed-PD service policies are compared; P borrow, D1/D2 and other hardware parameters are outside this stage",
            "QoS thresholds and arrival traces remain synthetic",
            "Service results reuse P49 interpolation and fluid DRAM rather than a merged operation-level DAG",
            "D-side area is partial and cannot be used as total SoC area",
            "All values are model proxies, not silicon measurements or physical signoff",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
