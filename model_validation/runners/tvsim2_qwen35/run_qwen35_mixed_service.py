"""P50: synthetic multi-request Prefill/Decode service on 8P+D8 hardware.

The trace is an explicit assumption, not a measured arrival distribution.  All
phase costs come from P38/P39 and P49.  P50 adds service scheduling and shared
DRAM contention; it does not create a merged operation-level event graph.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Literal

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    P8_IDLE_SRAM_BANKS,
    load_physical_calibrations,
)
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import (
    POLICIES,
    MixedServiceScheduler,
    PhaseCost,
    RequestSpec,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P38 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_global/qwen35_prefill_global_v1.json"
P39 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/qwen35_prefill_energy_v1.json"
P49 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json"
P56 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_count_dse/qwen35_dtree_count_dse_v1.json"
P58 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_d4_tree_count_dse/qwen35_d4_tree_count_dse_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_mixed_service/qwen35_mixed_service_v1.json"
PREFILL_CONFIG = "8p_full_h_broadcast_64GBps_2group"


def synthetic_trace(prefill_cycles: int) -> list[RequestSpec]:
    """Four finite B8 requests; arrivals are fractions of standalone Prefill."""
    return [
        RequestSpec("r0_l256", 0, 256),
        RequestSpec("r1_l512", prefill_cycles // 4, 512),
        RequestSpec("r2_l256", 3 * prefill_cycles // 4, 256),
        RequestSpec("r3_l1024", 5 * prefill_cycles // 4, 1024),
    ]


def _anchor_map(evidence: dict, mode: str, field: str) -> dict[int, float]:
    return {
        int(history): row[field]
        for history, row in evidence["anchors"][mode].items()
    }


def _comparison(row: dict, baseline: dict) -> dict[str, float]:
    return {
        "makespan_reduction_percent": 100 * (1 - row["makespan_cycles"] / baseline["makespan_cycles"]),
        "throughput_increase_percent": 100 * (
            row["aggregate_output_tokens_per_second"] / baseline["aggregate_output_tokens_per_second"] - 1
        ),
        "average_tpot_change_percent": 100 * (
            row["average_tpot_cycles"] / baseline["average_tpot_cycles"] - 1
        ),
        "p95_tpot_change_percent": 100 * (
            row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"] - 1
        ),
        "energy_reduction_percent": 100 * (1 - row["energy_j"] / baseline["energy_j"]),
        "energy_per_token_reduction_percent": 100 * (
            1 - row["energy_per_output_token_j"] / baseline["energy_per_output_token_j"]
        ),
        "edp_reduction_percent": 100 * (1 - row["edp_j_s"] / baseline["edp_j_s"]),
    }


def load_service_inputs(
    d_mode: Literal["d4", "d8"] = "d8",
    trees_per_core: int = 16,
) -> tuple[
    dict, dict, PhaseCost, Callable[[Literal["P", "D"], int], PhaseCost], float, float
]:
    """Load P38/P39 costs and selected P49/P56 D-tree sequence anchors."""
    prefill_event = next(
        row for row in json.loads(P38.read_text(encoding="utf-8"))["results"]
        if row["configuration"] == PREFILL_CONFIG
    )
    prefill_energy = next(
        row for row in json.loads(P39.read_text(encoding="utf-8"))["results"]
        if row["configuration"] == PREFILL_CONFIG
    )
    sequence = json.loads(P49.read_text(encoding="utf-8"))
    if trees_per_core == 16:
        selected_anchors = sequence["anchors"][d_mode]
    elif trees_per_core in {4, 8, 32}:
        tree_path = P56 if d_mode == "d8" else P58
        tree_evidence = json.loads(tree_path.read_text(encoding="utf-8"))
        selected_anchors = tree_evidence["new_anchors"][str(trees_per_core)]
    else:
        raise ValueError(f"unsupported D configuration: {d_mode}/T{trees_per_core}")
    calibrations = load_physical_calibrations(ROOT)
    p_static_w = P8_IDLE_SRAM_BANKS * calibrations.sram_bank_leakage_w
    d_sample = selected_anchors["1024"]
    d_static_w = (
        d_sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
        + d_sample["sram_organization"]["core_count"]
        * d_sample["trees_per_core"]
        * calibrations.dtree_leakage_w
    )
    prefill_cost = PhaseCost(
        cycles=prefill_event["makespan_cycles_per_gdn_layer"],
        dram_bytes=prefill_event["dram_total_bytes"],
        dynamic_energy_j=prefill_energy["energy_j"] - prefill_energy["breakdown_j"]["sram_leakage"],
    )

    def selected_map(field: str) -> dict[int, float]:
        return {int(history): row[field] for history, row in selected_anchors.items()}

    cycle_maps = {
        "p_only": _anchor_map(sequence, "p_only", "cycles"),
        "dtree": selected_map("cycles"),
    }
    byte_maps = {
        "p_only": _anchor_map(sequence, "p_only", "dram_total_bytes"),
        "dtree": selected_map("dram_total_bytes"),
    }
    energy_maps = {
        "p_only": _anchor_map(sequence, "p_only", "dynamic_energy_j"),
        "dtree": selected_map("dynamic_energy_j"),
    }

    def decode_cost(resource: Literal["P", "D"], history: int) -> PhaseCost:
        mode = "p_only" if resource == "P" else "dtree"
        return PhaseCost(
            cycles=interpolate(cycle_maps[mode], history),
            dram_bytes=interpolate(byte_maps[mode], history),
            dynamic_energy_j=interpolate(energy_maps[mode], history),
        )

    return prefill_event, sequence, prefill_cost, decode_cost, p_static_w, d_static_w


def main() -> None:
    prefill_event, sequence, prefill_cost, decode_cost, p_static_w, d_static_w = load_service_inputs()
    requests = synthetic_trace(prefill_event["makespan_cycles_per_gdn_layer"])
    rows = []
    for policy in POLICIES:
        scheduler = MixedServiceScheduler(
            requests,
            policy,
            prefill_cost,
            decode_cost,
            dram_bytes_per_cycle=prefill_event["dram_bytes_per_cycle"],
            p_static_power_w=p_static_w,
            d_static_power_w=d_static_w,
        )
        rows.append(scheduler.run())
        print(f"completed {policy}: {len(rows[-1]['events'])} phase/token events", flush=True)
    baseline = next(row for row in rows if row["policy"] == "p_only")
    for row in rows:
        row["comparison_vs_same_hardware_p_only"] = _comparison(row, baseline)

    single_request_validation = []
    p49_by_config = {row["configuration"]: row for row in sequence["results"]}
    for policy in POLICIES:
        result = MixedServiceScheduler(
            [RequestSpec("single_l256", 0, 256)],
            policy,
            prefill_cost,
            decode_cost,
            dram_bytes_per_cycle=prefill_event["dram_bytes_per_cycle"],
            p_static_power_w=p_static_w,
            d_static_power_w=d_static_w,
        ).run()
        decode_mode = "p_only" if policy == "p_only" else "d8"
        reference = p49_by_config[f"8p_d8_{decode_mode}_b8_lin1024_lout256"]
        single_request_validation.append({
            "policy": policy,
            "cycles": result["makespan_cycles"],
            "p49_cycles": reference["total_cycles"],
            "cycle_error_percent": 100 * (result["makespan_cycles"] / reference["total_cycles"] - 1),
            "energy_j": result["energy_j"],
            "p49_energy_j": reference["energy_j"],
            "energy_error_percent": 100 * (result["energy_j"] / reference["energy_j"] - 1),
        })

    result = {
        "schema": "tvsim.qwen35_mixed_service.v1",
        "scope": {
            "hardware": "same 8P+D8 hardware for all policies; D8=8 cores x 16 trees, 64-lane 7-cycle II=1 trees",
            "workload": "four synthetic B=8, Lin=1024 requests with Lout=256/512/256/1024",
            "trace_assumption": "arrivals at 0, 1/4, 3/4 and 5/4 of standalone Prefill cycles; no measured arrival trace or QoS target",
            "scheduling": "Prefill FCFS and non-preemptive; cached Decode tokens non-preemptive and round-robin; no EOS or early exit",
            "policies": "p_only=P executes all phases; fixed_pd=P Prefill plus D8 Decode; p_borrow=idle P may execute Decode without concurrent tokens of one request",
            "dram": "single shared 128 B/cycle resource; max-min fair fluid allocation of each active phase's event-derived average demand; no standalone speedup under contention",
            "energy": "phase dynamic energy plus always-on P/D SRAM and D-tree static leakage integrated over global makespan; no power gating",
            "time_unit": "cycles; seconds and throughput explicitly at 500 MHz",
        },
        "trace": [asdict(request) for request in requests],
        "prefill_cost": asdict(prefill_cost),
        "static_power_w": {"p_sram": p_static_w, "d_sram_and_dtree": d_static_w},
        "results": rows,
        "single_request_validation": single_request_validation,
        "summary": {
            "highest_throughput_policy": max(rows, key=lambda row: row["aggregate_output_tokens_per_second"])["policy"],
            "lowest_energy_policy": min(rows, key=lambda row: row["energy_j"])["policy"],
            "lowest_energy_per_token_policy": min(rows, key=lambda row: row["energy_per_output_token_j"])["policy"],
            "lowest_average_tpot_policy": min(rows, key=lambda row: row["average_tpot_cycles"])["policy"],
            "lowest_p95_tpot_policy": min(rows, key=lambda row: row["p95_tpot_cycles"])["policy"],
        },
        "limitations": [
            "The arrival trace is synthetic and illustrative; no production arrival distribution, QoS, admission control or preemption is claimed",
            "Shared DRAM uses a fluid average-bandwidth proxy, not a merged operation-level DAG, beat-level NoC or command-level DRAM timing",
            "Only B=8, Lin=1024 and the audited history range are covered; no extrapolation to B1/2/4 or other Lin",
            "Decode costs retain P49 anchored interpolation and its measured held-out error; not every token was replayed through the full operation graph",
            "Embedding, sampling, EOS/early exit, admission and production kernels are not modeled",
            "Idle power includes always-on SRAM and D-tree leakage only; vector/SFU/clock/NoC idle and power gating remain open",
            "All performance, energy and EDP values are model proxies, not silicon measurements or physical signoff",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(
            f"{row['policy']:9s} cycles={row['makespan_cycles']:16.0f} "
            f"throughput={row['aggregate_output_tokens_per_second']:8.2f} token/s "
            f"TPOT={row['average_tpot_s_at_500mhz']:.6f}s "
            f"p95={row['p95_tpot_s_at_500mhz']:.6f}s E/token={row['energy_per_output_token_j']:.6f}J"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
