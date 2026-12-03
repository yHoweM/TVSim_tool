"""P66: D4/D8/D12/D16 core-count DSE at fixed P4/SA1/T16.

D12/D16 receive new operation-level event anchors. D4/D8 reuse the unchanged
P49 anchors, while P4 sequential-microbatch costs come from P60. The study
covers both full-Lout single-request integration and synthetic multi-request
service. No winner is prescribed: non-power-of-two D12 is evaluated under the
same traffic, timing, energy and area contracts as the other candidates.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import MixedServiceScheduler, PhaseCost
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import (
    BATCH,
    LIN,
    LOUTS,
    VALIDATION_HISTORIES,
    anchor_histories,
    interpolate,
    run_anchor,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import (
    LOUT_MIXES,
    _compact,
    sweep_trace,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_dtree_qos_pareto import _map
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _is_dominated, _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler import TPOT_LIMIT, TTFT_LIMIT
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P49 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json"
P60 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"
P62 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto_full/qwen35_pcore_dtree_qos_pareto_full_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
ANCHOR_DIR = OUTPUT.parent / "anchors"
P_CORES = 4
SA_COUNT = 1
TREES_PER_CORE = 16
D_COUNTS = (4, 8, 12, 16)
NEW_D_COUNTS = (12, 16)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _static_power(sample: dict[str, Any], calibrations) -> float:
    return (
        sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
        + sample["sram_organization"]["core_count"]
        * sample["trees_per_core"]
        * calibrations.dtree_leakage_w
    )


def main() -> None:
    sequence = _load(P49)
    p60 = _load(P60)
    p62 = _load(P62)
    calibrations = load_physical_calibrations(ROOT)
    nominal = sensitivity_configs()["nominal"]
    histories = anchor_histories()
    anchors: dict[int, dict[int, dict[str, Any]]] = {
        cores: {
            int(history): row
            for history, row in sequence["anchors"][f"d{cores}"].items()
        }
        for cores in (4, 8)
    }
    validation = []
    for cores in NEW_D_COUNTS:
        mode = f"d{cores}"
        anchors[cores] = {
            history: run_anchor(
                mode, history, calibrations, nominal, ANCHOR_DIR,
                trees_per_core=TREES_PER_CORE,
            )
            for history in histories
        }
        cycle_map = _map(anchors[cores], "cycles")
        energy_map = _map(anchors[cores], "active_energy_j")
        for history in VALIDATION_HISTORIES:
            actual = run_anchor(
                mode, history, calibrations, nominal, ANCHOR_DIR,
                trees_per_core=TREES_PER_CORE,
            )
            predicted_cycles = interpolate(cycle_map, history)
            predicted_energy = interpolate(energy_map, history)
            validation.append({
                "d_cores": cores,
                "history_tokens": history,
                "actual_cycles": actual["cycles"],
                "predicted_cycles": predicted_cycles,
                "cycle_error_percent": 100 * (predicted_cycles / actual["cycles"] - 1),
                "actual_active_energy_j": actual["active_energy_j"],
                "predicted_active_energy_j": predicted_energy,
                "energy_error_percent": 100 * (predicted_energy / actual["active_energy_j"] - 1),
            })

    prefill = p60["prefill_anchor_summary"][str(P_CORES)]
    prefill_cost = PhaseCost(
        cycles=prefill["b8_cycles"],
        dram_bytes=prefill["b8_dram_bytes"],
        dynamic_energy_j=prefill["b8_dynamic_energy_j"],
    )
    p_anchors = {
        int(history): row
        for history, row in p60["decode_anchor_summary"][str(P_CORES)].items()
    }
    passes = BATCH // P_CORES
    p_static_w = P_CORES * 67 * calibrations.sram_bank_leakage_w
    p_area = p60["area_model"]["p"][str(P_CORES)]["total_mm2"]
    d_static = {cores: _static_power(anchors[cores][LIN], calibrations) for cores in D_COUNTS}

    single_request_rows = []
    for lout in LOUTS:
        step_histories = range(LIN, LIN + lout - 1)
        for cores in D_COUNTS:
            for decode_mode in ("p_only", "dtree"):
                source = p_anchors if decode_mode == "p_only" else anchors[cores]
                scale = passes if decode_mode == "p_only" else 1
                decode_cycles = scale * sum(
                    interpolate(_map(source, "cycles"), history) for history in step_histories
                )
                decode_dynamic = scale * sum(
                    interpolate(_map(source, "dynamic_energy_j"), history) for history in step_histories
                )
                total_cycles = prefill_cost.cycles + decode_cycles
                total_time = total_cycles / FREQUENCY_HZ
                static_energy = (p_static_w + d_static[cores]) * total_time
                energy = prefill_cost.dynamic_energy_j + decode_dynamic + static_energy
                sample = anchors[cores][LIN]
                single_request_rows.append({
                    "configuration": f"p4_sa1_d{cores}t16_{decode_mode}_b8_lin{LIN}_lout{lout}",
                    "p_cores": P_CORES,
                    "sa_per_p_core": SA_COUNT,
                    "d_cores": cores,
                    "trees_per_d_core": TREES_PER_CORE,
                    "total_cores": P_CORES + cores,
                    "output_tokens": lout,
                    "decode_mode": decode_mode,
                    "d_sram_banks": sample["sram_organization"]["total_banks"],
                    "d_area_mm2": sample["area"]["total_mm2"],
                    "audited_pd_area_mm2": p_area + sample["area"]["total_mm2"],
                    "prefill_cycles": prefill_cost.cycles,
                    "decode_cycles": decode_cycles,
                    "total_cycles": total_cycles,
                    "total_time_s": total_time,
                    "average_tpot_proxy_s": decode_cycles / FREQUENCY_HZ / (lout - 1),
                    "prefill_dynamic_energy_j": prefill_cost.dynamic_energy_j,
                    "decode_dynamic_energy_j": decode_dynamic,
                    "timeline_static_energy_j": static_energy,
                    "energy_j": energy,
                    "energy_per_output_token_j": energy / (BATCH * lout),
                    "edp_j_s": energy * total_time,
                })

    single_summary = {}
    for lout in LOUTS:
        subset = [row for row in single_request_rows if row["output_tokens"] == lout]
        single_summary[f"Lout{lout}"] = {
            "lowest_energy_configuration": min(subset, key=lambda row: row["energy_j"])["configuration"],
            "lowest_edp_configuration": min(subset, key=lambda row: row["edp_j_s"])["configuration"],
            "lowest_cycles_configuration": min(subset, key=lambda row: row["total_cycles"])["configuration"],
        }

    scenarios = []
    common_prefill_cycles = p60["prefill_anchor_summary"]["8"]["cycles_per_microbatch"]
    for mix_name, louts in LOUT_MIXES.items():
        requests = sweep_trace(louts, 4, common_prefill_cycles)
        rows = []
        for cores in D_COUNTS:
            d_anchors = anchors[cores]
            d_sample = d_anchors[1024]
            d_area = d_sample["area"]["total_mm2"]

            def decode_cost(
                resource: Literal["P", "D"],
                history: int,
                *,
                d_anchors=d_anchors,
            ) -> PhaseCost:
                selected = p_anchors if resource == "P" else d_anchors
                scale = passes if resource == "P" else 1
                return PhaseCost(
                    cycles=scale * interpolate(_map(selected, "cycles"), history),
                    dram_bytes=scale * interpolate(_map(selected, "dram_total_bytes"), history),
                    dynamic_energy_j=scale * interpolate(_map(selected, "dynamic_energy_j"), history),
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
                    d_static_power_w=d_static[cores],
                ).run()
                row = _compact(result)
                row.update({
                    "configuration": f"p4_d{cores}t16_{policy_name}",
                    "p_cores": P_CORES,
                    "sa_per_p_core": SA_COUNT,
                    "d_cores": cores,
                    "trees_per_d_core": TREES_PER_CORE,
                    "total_cores": P_CORES + cores,
                    "d_sram_banks": d_sample["sram_organization"]["total_banks"],
                    "p_area_mm2": p_area,
                    "d_area_mm2": d_area,
                    "audited_pd_area_mm2": p_area + d_area,
                })
                rows.append(row)
        for cores in D_COUNTS:
            baseline = next(
                row for row in rows
                if row["configuration"] == f"p4_d{cores}t16_p_only_fair"
            )
            for row in (row for row in rows if row["d_cores"] == cores):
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
                    feasible, key=lambda row: (row["audited_pd_area_mm2"], row["energy_per_output_token_j"])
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

    reproduction = []
    for scenario in scenarios:
        reference_scenario = next(
            item for item in p62["scenarios"] if item["lout_mix"] == scenario["lout_mix"]
        )
        for current in (row for row in scenario["results"] if row["d_cores"] in {4, 8}):
            reference_name = current["configuration"].replace("d4t16", "d4t8").replace("d8t16", "d8t16")
            if current["d_cores"] == 4:
                # P62's D4 candidate is T8, so only D8/T16 is a reproduction row.
                continue
            reference = next(
                row for row in reference_scenario["results"] if row["configuration"] == reference_name
            )
            reproduction.append({
                "scenario": scenario["lout_mix"],
                "configuration": current["configuration"],
                "cycle_error_percent": 100 * (current["makespan_cycles"] / reference["makespan_cycles"] - 1),
                "energy_error_percent": 100 * (current["energy_j"] / reference["energy_j"] - 1),
            })
    for row in reproduction:
        assert abs(row["cycle_error_percent"]) < 1e-9, row
        assert abs(row["energy_error_percent"]) < 1e-9, row

    result = {
        "schema": "tvsim.qwen35_dcore_extended_dse.v1",
        "scope": {
            "hardware": "P4/SA1, 67 P-SRAM banks per P core; D4/D8/D12/D16, each with sixteen 64-lane 7-cycle II=1 trees",
            "single_request": "B8/Lin1024, Lout256/512/1024; P-only and D-tree Decode; 24 rows",
            "service": "three synthetic Lout mixes, P-only/fixed PD with Prefill priority; 24 rows",
            "new_event_evidence": "D12/D16 each have 17 real anchors and two held-out midpoints; D4/D8 reuse P49 and P4 reuses P60",
            "selection": "D12 is not privileged; identical timing, traffic, static/dynamic energy and area rules apply to all D counts",
            "area": "audited P+D content proxy; excludes NoC, DMA, PHY, controller and P&R",
        },
        "new_anchor_histories": histories,
        "new_anchors": {f"d{cores}": anchors[cores] for cores in NEW_D_COUNTS},
        "validation": validation,
        "single_request": {
            "results": single_request_rows,
            "summary": single_summary,
        },
        "scenarios": scenarios,
        "p62_d8t16_reproduction": reproduction,
        "summary": {
            "single_request": single_summary,
            "service_selections": {scenario["scenario_id"]: scenario["selection"] for scenario in scenarios},
            "lowest_edp_counts": dict(Counter(
                scenario["selection"]["lowest_edp"] for scenario in scenarios
            )),
            "lowest_energy_counts": dict(Counter(
                scenario["selection"]["lowest_energy_per_token"] for scenario in scenarios
            )),
        },
        "limitations": [
            "Only D core count is swept in this phase; P4/SA1, T16, SRAM organization and DRAM bandwidth are fixed",
            "D12/D16 full-Lout values use anchored interpolation rather than per-token event replay",
            "D12 has uneven 32-head ownership and only four GQA KV groups; this imbalance is modeled, not hidden",
            "Service uses synthetic requests, Decode interpolation and fluid DRAM rather than a merged multi-request event DAG",
            "Total-core power-of-two packaging is a layout preference, not a performance or DRAM-correctness requirement",
            "All values are model proxies, not silicon measurements, physical signoff or global optima",
        ],
    }
    _write(OUTPUT, result)
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
