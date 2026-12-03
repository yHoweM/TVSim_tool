"""P61: joint P-core/D-tree neighbor QoS Pareto using audited event anchors.

No new operation-level anchors are generated.  P1/P4/P8 sequential-microbatch
costs come from P60; D4/T8, D8/T8 and D8/T16 come from P58/P56/P49.  Every row
uses the same service scheduler, common absolute arrivals and static/dynamic
energy accounting as P60.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import MixedServiceScheduler, PhaseCost
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import (
    LOUT_MIXES,
    _compact,
    sweep_trace,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import (
    _is_dominated,
    _map,
    _write,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler import TPOT_LIMIT, TTFT_LIMIT

ROOT = Path(__file__).resolve().parents[3]
P49 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json"
P56 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_count_dse/qwen35_dtree_count_dse_v1.json"
P58 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_d4_tree_count_dse/qwen35_d4_tree_count_dse_v1.json"
P59 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto_v2/qwen35_tree_qos_pareto_v2_v1.json"
P60 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"
P61_REFERENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto/qwen35_pcore_dtree_qos_pareto_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto/qwen35_pcore_dtree_qos_pareto_v1.json"
P_COUNTS = (1, 4, 8)
D_HARDWARE = (("d4t8", "d4", 8), ("d8t8", "d8", 8), ("d8t16", "d8", 16))


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _selected_d_anchors(
    sequence: dict[str, Any],
    d56: dict[str, Any],
    d58: dict[str, Any],
    d_mode: str,
    trees: int,
) -> tuple[dict[int, dict[str, Any]], str]:
    if trees == 16:
        selected = sequence["anchors"][d_mode]
        source = "P49"
    else:
        evidence = d56 if d_mode == "d8" else d58
        selected = evidence["new_anchors"][str(trees)]
        source = "P56" if d_mode == "d8" else "P58"
    return {int(history): row for history, row in selected.items()}, source


def main() -> None:
    sequence = _load(P49)
    d56 = _load(P56)
    d58 = _load(P58)
    p60 = _load(P60)
    p59 = _load(P59)
    calibrations = load_physical_calibrations(ROOT)
    d_anchor_sets = {}
    d_sources = {}
    for name, mode, trees in D_HARDWARE:
        d_anchor_sets[name], d_sources[name] = _selected_d_anchors(sequence, d56, d58, mode, trees)

    common_prefill_cycles = p60["prefill_anchor_summary"]["8"]["cycles_per_microbatch"]
    scenarios = []
    for mix_name, louts in LOUT_MIXES.items():
        requests = sweep_trace(louts, 4, common_prefill_cycles)
        rows = []
        for p_cores in P_COUNTS:
            prefill = p60["prefill_anchor_summary"][str(p_cores)]
            prefill_cost = PhaseCost(
                cycles=prefill["b8_cycles"],
                dram_bytes=prefill["b8_dram_bytes"],
                dynamic_energy_j=prefill["b8_dynamic_energy_j"],
            )
            p_static_w = p_cores * 67 * calibrations.sram_bank_leakage_w
            p_area = p60["area_model"]["p"][str(p_cores)]["total_mm2"]
            p_anchors = {
                int(history): row
                for history, row in p60["decode_anchor_summary"][str(p_cores)].items()
            }
            passes = 8 // p_cores
            for d_name, _, _ in D_HARDWARE:
                d_anchors = d_anchor_sets[d_name]
                d_sample = d_anchors[1024]
                d_static_w = (
                    d_sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
                    + d_sample["sram_organization"]["core_count"]
                    * d_sample["trees_per_core"]
                    * calibrations.dtree_leakage_w
                )
                d_area = d_sample["area"]["total_mm2"]

                def decode_cost(
                    resource: Literal["P", "D"],
                    history: int,
                    *,
                    p=p_cores,
                    passes=passes,
                    d_anchors=d_anchors,
                ) -> PhaseCost:
                    anchors = p_anchors if resource == "P" else d_anchors
                    scale = passes if resource == "P" else 1
                    return PhaseCost(
                        cycles=scale * interpolate(_map(anchors, "cycles"), history),
                        dram_bytes=scale * interpolate(_map(anchors, "dram_total_bytes"), history),
                        dynamic_energy_j=scale * interpolate(_map(anchors, "dynamic_energy_j"), history),
                    )

                for policy_name, policy in (("p_only_fair", "p_only"), ("fixed_prefill", "fixed_pd")):
                    result = MixedServiceScheduler(
                        requests,
                        policy,
                        prefill_cost,
                        decode_cost,
                        dram_bytes_per_cycle=128,
                        dram_policy="prefill_priority" if policy == "fixed_pd" else "fair",
                        p_static_power_w=p_static_w,
                        d_static_power_w=d_static_w,
                    ).run()
                    row = _compact(result)
                    row.update({
                        "configuration": f"p{p_cores}_{d_name}_{policy_name}",
                        "p_cores": p_cores,
                        "d_hardware": d_name,
                        "sequential_microbatches_per_b8_phase": passes,
                        "sa_per_p_core": 1,
                        "p_sram_banks_per_core": 67,
                        "d_area_mm2": d_area,
                        "p_area_mm2": p_area,
                        "audited_pd_area_mm2": p_area + d_area,
                    })
                    rows.append(row)
        for p_cores in P_COUNTS:
            for d_name, _, _ in D_HARDWARE:
                prefix = f"p{p_cores}_{d_name}"
                baseline = next(row for row in rows if row["configuration"] == f"{prefix}_p_only_fair")
                for row in (row for row in rows if row["configuration"].startswith(prefix)):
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
            "scenario_id": f"{mix_name}_common_gap4_p8prefill",
            "lout_mix": mix_name,
            "trace": [asdict(request) for request in requests],
            "results": rows,
            "selection": {
                "feasible_configurations": [row["configuration"] for row in feasible],
                "lowest_energy_per_token": min(feasible, key=lambda row: row["energy_per_output_token_j"])["configuration"],
                "lowest_edp": min(feasible, key=lambda row: row["edp_j_s"])["configuration"],
                "lowest_p95_tpot": min(feasible, key=lambda row: row["p95_tpot_cycles"])["configuration"],
                "highest_throughput": max(feasible, key=lambda row: row["aggregate_output_tokens_per_second"])["configuration"],
                "smallest_audited_pd_area": min(
                    feasible,
                    key=lambda row: (row["audited_pd_area_mm2"], row["energy_per_output_token_j"]),
                )["configuration"],
                "area_energy_edp_tpot_throughput_pareto": [
                    row["configuration"] for row in feasible
                    if not any(_is_dominated(row, other) for other in feasible if other is not row)
                ],
                "fixed_pd_area_energy_edp_tpot_throughput_pareto": [
                    row["configuration"] for row in fixed
                    if not any(_is_dominated(row, other) for other in fixed if other is not row)
                ],
            },
        })
        print(f"completed {mix_name}: {scenarios[-1]['selection']}", flush=True)

    p60_reproduction = []
    for scenario in scenarios:
        reference_scenario = next(
            item for item in p60["scenarios"] if item["lout_mix"] == scenario["lout_mix"]
        )
        for p_cores in P_COUNTS:
            for policy_name in ("p_only_fair", "fixed_prefill"):
                current = next(
                    row for row in scenario["results"]
                    if row["configuration"] == f"p{p_cores}_d8t16_{policy_name}"
                )
                reference = next(
                    row for row in reference_scenario["results"]
                    if row["configuration"] == f"p{p_cores}_{policy_name}"
                )
                p60_reproduction.append({
                    "scenario": scenario["lout_mix"],
                    "configuration": f"p{p_cores}_d8t16_{policy_name}",
                    "cycle_error_percent": 100 * (current["makespan_cycles"] / reference["makespan_cycles"] - 1),
                    "energy_error_percent": 100 * (current["energy_j"] / reference["energy_j"] - 1),
                })
    p59_short = next(item for item in p59["scenarios"] if item["scenario_id"] == "short_gap4p")
    p61_short = scenarios[0]
    p59_reproduction = []
    for d_name, _, _ in D_HARDWARE:
        for policy_name in ("p_only_fair", "fixed_prefill"):
            current = next(
                row for row in p61_short["results"]
                if row["configuration"] == f"p8_{d_name}_{policy_name}"
            )
            reference = next(
                row for row in p59_short["results"]
                if row["configuration"] == f"{d_name}_{policy_name}"
            )
            p59_reproduction.append({
                "configuration": f"p8_{d_name}_{policy_name}",
                "cycle_error_percent": 100 * (current["makespan_cycles"] / reference["makespan_cycles"] - 1),
                "energy_error_percent": 100 * (current["energy_j"] / reference["energy_j"] - 1),
            })
    full_grid = P_COUNTS == (1, 2, 4, 8)
    p61_reproduction = []
    if full_grid:
        p61 = _load(P61_REFERENCE)
        for scenario in scenarios:
            reference_scenario = next(
                item for item in p61["scenarios"] if item["lout_mix"] == scenario["lout_mix"]
            )
            for current in scenario["results"]:
                if current["p_cores"] == 2:
                    continue
                reference = next(
                    row for row in reference_scenario["results"]
                    if row["configuration"] == current["configuration"]
                )
                p61_reproduction.append({
                    "scenario": scenario["lout_mix"],
                    "configuration": current["configuration"],
                    "cycle_error_percent": 100 * (current["makespan_cycles"] / reference["makespan_cycles"] - 1),
                    "energy_error_percent": 100 * (current["energy_j"] / reference["energy_j"] - 1),
                })
    for row in p60_reproduction + p59_reproduction + p61_reproduction:
        assert abs(row["cycle_error_percent"]) < 1e-9, row
        assert abs(row["energy_error_percent"]) < 1e-9, row

    p_names = "/".join(f"P{p}" for p in P_COUNTS)
    hardware_points = len(P_COUNTS) * len(D_HARDWARE)
    result = {
        "schema": "tvsim.qwen35_pcore_dtree_qos_pareto_full.v1" if full_grid else "tvsim.qwen35_pcore_dtree_qos_pareto.v1",
        "scope": {
            "hardware_sweep": f"{p_names} x D4/T8, D8/T8, D8/T16; one SA and 67 P-SRAM banks per P core",
            "event_evidence": "no new anchors; P60 sequential-microbatch P costs and P49/P56/P58 D-tree anchors",
            "matrix": f"three Lout mixes, {hardware_points} hardware points, P-only and fixed PD with Prefill priority; {hardware_points * 2 * len(scenarios)} rows",
            "service": "common absolute arrivals at four times the P8 Prefill cycles; shared 128 B/cycle fluid DRAM",
            "qos": "p95 TTFT <= 1.05x and p95 TPOT <= 1.10x of each P/D configuration's same-hardware P-only",
            "pareto": "feasible rows jointly minimize audited P+D area, energy/token, EDP and p95 TPOT and maximize throughput",
            "area": "P60 P-core proxy plus the selected audited D area; excludes NoC, DMA, PHY, controller and P&R overhead",
        },
        "d_anchor_sources": {
            name: {
                "source": d_sources[name],
                "anchor_count": len(d_anchor_sets[name]),
                "d_area_mm2": d_anchor_sets[name][1024]["area"]["total_mm2"],
                "d_sram_banks": d_anchor_sets[name][1024]["sram_organization"]["total_banks"],
            }
            for name, _, _ in D_HARDWARE
        },
        "area_model": {
            "p": p60["area_model"]["p"],
            "d": {name: d_anchor_sets[name][1024]["area"] for name, _, _ in D_HARDWARE},
        },
        "p60_reproduction": p60_reproduction,
        "p59_reproduction": p59_reproduction,
        "p61_reproduction": p61_reproduction,
        "scenarios": scenarios,
        "summary": {
            "scenario_count": len(scenarios),
            "rows_per_scenario": len(scenarios[0]["results"]),
            "selections": {scenario["scenario_id"]: scenario["selection"] for scenario in scenarios},
        },
        "limitations": [
            "The explicit P1/P2/P4/P8 by three-D-candidate grid is covered; other SA/SRAM/DRAM and D configurations are not claimed" if full_grid else "Only the 3x3 neighbor cross-product is compared; P2, other SA/SRAM/DRAM configurations and the full P1/P2/P4/P8 by all-D space are not claimed",
            "P60 sequential microbatch composition is not a merged B8 operation-level DAG and assumes no inter-microbatch overlap or extra weight reuse",
            "Service uses synthetic requests, Decode interpolation and average-bandwidth fluid DRAM rather than a merged multi-request event graph",
            "Area and energy are model proxies with the same exclusions as P60; no silicon measurement or physical signoff is claimed",
        ],
    }
    _write(OUTPUT, result)
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
