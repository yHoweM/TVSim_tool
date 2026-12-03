"""P60: fixed-B8 P-core-count DSE using sequential microbatch event anchors.

P1/P2/P4 Prefill and P-only Decode anchors are real operation-level event
replays.  A B8 request is composed of 8/P sequential B=P microbatches; this is
an explicit sequence proxy, not a merged B8 operation graph.  P8 and D8/T16
reuse P38/P39/P49.  The service stage uses the P59 scheduler, one common arrival
trace, D8/T16, and the same P-SRAM/D static-energy accounting.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_energy import (
    decode_compute_actions_per_core,
    decode_local_sram_traffic_per_core,
    evaluate_decode_energy,
)
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    build_qwen35_decode_graph,
    decode_macs_per_core,
    independent_decode_macs_per_core,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import MixedServiceScheduler, PhaseCost, RequestSpec
from model_validation.runners.tvsim2_qwen35.qwen35_pcore_physical import audited_p_area
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import (
    compute_actions_per_core,
    evaluate_prefill_energy,
    local_sram_traffic_per_core,
    sensitivity_configs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import (
    LM_HEAD_LOGICAL_TILES,
    build_qwen35_prefill_graph,
    prefill_physical_capacity_kib,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import (
    traffic_contract as decode_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import (
    VALIDATION_HISTORIES,
    anchor_histories,
    interpolate,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import (
    LOUT_MIXES,
    _compact,
    sweep_trace,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_global import (
    traffic_contract as prefill_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler import TPOT_LIMIT, TTFT_LIMIT

ROOT = Path(__file__).resolve().parents[3]
P38 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_global/qwen35_prefill_global_v1.json"
P39 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/qwen35_prefill_energy_v1.json"
P49 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json"
P59 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto_v2/qwen35_tree_qos_pareto_v2_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"
ANCHOR_DIR = OUTPUT.parent / "anchors"
PREFILL_CONFIG = "8p_full_h_broadcast_64GBps_2group"
P_COUNTS = (1, 2, 4, 8)
BATCH = 8
KIB = 1024


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _p8_prefill() -> dict[str, Any]:
    event = next(row for row in _load(P38)["results"] if row["configuration"] == PREFILL_CONFIG)
    energy = next(row for row in _load(P39)["results"] if row["configuration"] == PREFILL_CONFIG)
    return {"p_cores": 8, "event": event, "energy": energy, "source": "P38/P39"}


def run_prefill_anchor(
    p_cores: int,
    graph: list[dict[str, Any]],
    nominal,
    rebuild: bool = False,
) -> dict[str, Any]:
    path = ANCHOR_DIR / f"prefill_p{p_cores}.json"
    if path.exists() and not rebuild:
        return _load(path)
    event = schedule_global_gdn(
        graph,
        core_count=p_cores,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
        dram_arbitration="round_robin",
    )
    cycles = event["makespan_cycles_per_gdn_layer"]
    case = {
        "configuration": f"p{p_cores}_full_h_broadcast_64GBps_2group",
        "core_count": p_cores,
        "physical_capacity": prefill_physical_capacity_kib(2, "full_h"),
        **event,
        "modeled_first_token_cycles": cycles,
    }
    contract = prefill_traffic_contract(graph)
    expected_weight = (
        contract["body_weight_kib"] + p_cores * contract["lm_head_weight_kib"]
    ) * KIB
    expected_activation = p_cores * contract["activation_read_kib"] * KIB
    expected_write = p_cores * KIB * (
        contract["checkpoint_write_kib"]
        + contract["kv_write_kib"]
        + contract["gdn_state_write_kib"]
    )
    assert event["dram_weight_bytes"] == expected_weight
    assert event["dram_x_bytes"] == expected_activation
    assert event["dram_write_bytes"] == expected_write
    assert event["noc_leaf_bytes"] == p_cores * contract["noc_leaf_per_core_kib"] * KIB
    lm_ops = [op for op in graph if op["kind"] == "lm_head"]
    expected_tiles = (LM_HEAD_LOGICAL_TILES + p_cores - 1) // p_cores
    assert len(lm_ops) == expected_tiles
    assert all(op["gemm_m"] == p_cores for op in lm_ops)
    physical_tiles = p_cores * len(lm_ops)
    lm_mac_audit = {
        "logical_vocab_tiles": LM_HEAD_LOGICAL_TILES,
        "tiles_per_core": len(lm_ops),
        "physical_vocab_tiles_all_cores": physical_tiles,
        "logical_macs_all_cores": p_cores * LM_HEAD_LOGICAL_TILES * 4096 * 128,
        "physical_macs_all_cores": p_cores * physical_tiles * 4096 * 128,
    }
    assert lm_mac_audit["physical_macs_all_cores"] >= lm_mac_audit["logical_macs_all_cores"]
    energy = evaluate_prefill_energy(
        case,
        compute_actions_per_core(graph),
        local_sram_traffic_per_core(graph),
        nominal,
    )
    row = {
        "p_cores": p_cores,
        "event": event,
        "energy": energy,
        "traffic_contract_per_core": contract,
        "lm_head_mac_audit": lm_mac_audit,
        "source": "new P60 operation-level event replay",
    }
    _write(path, row)
    print(f"prefill P{p_cores}: cycles={cycles} E={energy['energy_j']:.6f} J", flush=True)
    return row


def run_decode_anchor(
    p_cores: int,
    history: int,
    nominal,
    rebuild: bool = False,
) -> dict[str, Any]:
    path = ANCHOR_DIR / f"decode_p{p_cores}_h{history}.json"
    if path.exists() and not rebuild:
        return _load(path)
    graph = build_qwen35_decode_graph(batch=p_cores, history_tokens=history)
    event = schedule_global_gdn(
        graph,
        core_count=p_cores,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
        dram_arbitration="round_robin",
    )
    cycles = event["makespan_cycles_per_gdn_layer"]
    case = {
        "configuration": f"p{p_cores}_b{p_cores}_h{history}",
        "batch": p_cores,
        "history_tokens": history,
        **event,
        "modeled_decode_step_cycles": cycles,
        "traffic_contract_per_core": decode_traffic_contract(graph),
    }
    measured = decode_macs_per_core(graph)
    independent = independent_decode_macs_per_core(p_cores, history)
    assert measured["total_padded"] == independent["total_padded"]
    energy = evaluate_decode_energy(
        case,
        decode_compute_actions_per_core(graph),
        decode_local_sram_traffic_per_core(graph),
        nominal,
    )
    row = {
        "p_cores": p_cores,
        "history_tokens": history,
        "cycles": cycles,
        "dynamic_energy_j": energy["dynamic_energy_j"],
        "active_energy_j": energy["energy_j"],
        "dram_total_bytes": event["dram_total_bytes"],
        "noc_leaf_bytes": event["noc_leaf_bytes"],
        "mac_audit": {"graph": measured, "independent": independent},
        "energy_breakdown_j": energy["breakdown_j"],
        "source": "new P60 operation-level event replay",
    }
    _write(path, row)
    print(f"decode P{p_cores} h={history}: cycles={cycles}", flush=True)
    return row


def _map(anchors: dict[int, dict[str, Any]], field: str) -> dict[int, float]:
    return {history: row[field] for history, row in anchors.items()}


def _is_dominated(row: dict[str, Any], other: dict[str, Any]) -> bool:
    minimization = (
        "audited_pd_area_mm2",
        "energy_per_output_token_j",
        "edp_j_s",
        "p95_tpot_cycles",
    )
    return (
        all(other[key] <= row[key] for key in minimization)
        and other["aggregate_output_tokens_per_second"] >= row["aggregate_output_tokens_per_second"]
        and (
            any(other[key] < row[key] for key in minimization)
            or other["aggregate_output_tokens_per_second"] > row["aggregate_output_tokens_per_second"]
        )
    )


def main() -> None:
    rebuild = bool(os.environ.get("QWEN35_PCORE_REBUILD"))
    nominal = sensitivity_configs()["nominal"]
    sequence = _load(P49)
    histories = anchor_histories()
    prefill: dict[int, dict[str, Any]] = {}
    decode: dict[int, dict[int, dict[str, Any]]] = {}
    new_prefill_anchors = 0
    new_decode_anchors = 0
    for p_cores in P_COUNTS:
        if p_cores == 8:
            prefill[p_cores] = _p8_prefill()
            decode[p_cores] = {
                int(history): row for history, row in sequence["anchors"]["p_only"].items()
            }
            continue
        graph = build_qwen35_prefill_graph(
            vector_lanes=256,
            group_buffers=2,
            ffn_mode="full_h",
            lm_head_core_count=p_cores,
            lm_head_active_batch=p_cores,
        )
        path = ANCHOR_DIR / f"prefill_p{p_cores}.json"
        new_prefill_anchors += int(not path.exists() or rebuild)
        prefill[p_cores] = run_prefill_anchor(p_cores, graph, nominal, rebuild)
        decode[p_cores] = {}
        for history in histories:
            path = ANCHOR_DIR / f"decode_p{p_cores}_h{history}.json"
            new_decode_anchors += int(not path.exists() or rebuild)
            decode[p_cores][history] = run_decode_anchor(p_cores, history, nominal, rebuild)

    validation = []
    for p_cores in P_COUNTS:
        if p_cores == 8:
            for row in sequence["validation"]:
                if row["mode"] == "p_only":
                    validation.append({
                        "p_cores": 8,
                        "mode": "p_only",
                        "history_tokens": row["history_tokens"],
                        "actual_cycles": row["actual_cycles"],
                        "predicted_cycles": row["predicted_cycles"],
                        "cycle_error_percent": row["cycle_error_percent"],
                        "actual_active_energy_j": row["actual_active_energy_j"],
                        "predicted_active_energy_j": row["predicted_active_energy_j"],
                        "energy_error_percent": row["energy_error_percent"],
                    })
            continue
        cycle_map = _map(decode[p_cores], "cycles")
        energy_map = _map(decode[p_cores], "active_energy_j")
        for history in VALIDATION_HISTORIES:
            path = ANCHOR_DIR / f"decode_p{p_cores}_h{history}.json"
            new_decode_anchors += int(not path.exists() or rebuild)
            actual = run_decode_anchor(p_cores, history, nominal, rebuild)
            predicted_cycles = interpolate(cycle_map, history)
            predicted_energy = interpolate(energy_map, history)
            validation.append({
                "p_cores": p_cores,
                "mode": "p_only",
                "history_tokens": history,
                "actual_cycles": actual["cycles"],
                "predicted_cycles": predicted_cycles,
                "cycle_error_percent": 100 * (predicted_cycles / actual["cycles"] - 1),
                "actual_active_energy_j": actual["active_energy_j"],
                "predicted_active_energy_j": predicted_energy,
                "energy_error_percent": 100 * (predicted_energy / actual["active_energy_j"] - 1),
            })

    calibrations = load_physical_calibrations(ROOT)
    d_sample = sequence["anchors"]["d8"]["1024"]
    d_static_w = (
        d_sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
        + d_sample["sram_organization"]["core_count"]
        * d_sample["trees_per_core"]
        * calibrations.dtree_leakage_w
    )
    common_prefill_cycles = prefill[8]["event"]["makespan_cycles_per_gdn_layer"]
    scenarios = []
    for mix_name, louts in LOUT_MIXES.items():
        rows = []
        # Every hardware sees exactly the same absolute arrival cycles.  The gap
        # is four times the P8 Prefill anchor, not each point's own Prefill time.
        requests = sweep_trace(louts, 4, common_prefill_cycles)
        for p_cores in P_COUNTS:
            passes = BATCH // p_cores
            prefill_event = prefill[p_cores]["event"]
            prefill_energy = prefill[p_cores]["energy"]
            prefill_dynamic = prefill_energy["energy_j"] - prefill_energy["breakdown_j"]["sram_leakage"]
            prefill_cost = PhaseCost(
                cycles=passes * prefill_event["makespan_cycles_per_gdn_layer"],
                dram_bytes=passes * prefill_event["dram_total_bytes"],
                dynamic_energy_j=passes * prefill_dynamic,
            )
            p_static_w = p_cores * 67 * calibrations.sram_bank_leakage_w
            p_area = audited_p_area(p_cores, calibrations)
            pd_area = p_area["total_mm2"] + d_sample["area"]["total_mm2"]

            def decode_cost(resource: Literal["P", "D"], history: int, *, p=p_cores, passes=passes) -> PhaseCost:
                anchors = decode[p] if resource == "P" else {
                    int(token_history): row for token_history, row in sequence["anchors"]["d8"].items()
                }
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
                    dram_bytes_per_cycle=prefill_event["dram_bytes_per_cycle"],
                    dram_policy="prefill_priority" if policy == "fixed_pd" else "fair",
                    p_static_power_w=p_static_w,
                    d_static_power_w=d_static_w,
                ).run()
                row = _compact(result)
                row.update({
                    "configuration": f"p{p_cores}_{policy_name}",
                    "p_cores": p_cores,
                    "sa_per_p_core": 1,
                    "p_sram_banks_per_core": 67,
                    "sequential_microbatches_per_b8_phase": passes,
                    "d_hardware": "d8t16",
                    "p_area_mm2": p_area["total_mm2"],
                    "d_area_mm2": d_sample["area"]["total_mm2"],
                    "audited_pd_area_mm2": pd_area,
                })
                rows.append(row)
        for p_cores in P_COUNTS:
            baseline = next(row for row in rows if row["configuration"] == f"p{p_cores}_p_only_fair")
            for row in (row for row in rows if row["p_cores"] == p_cores):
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

    p59_short = next(scenario for scenario in _load(P59)["scenarios"] if scenario["scenario_id"] == "short_gap4p")
    p60_short = scenarios[0]
    reproduction = []
    for policy_name in ("p_only_fair", "fixed_prefill"):
        current = next(row for row in p60_short["results"] if row["configuration"] == f"p8_{policy_name}")
        reference = next(row for row in p59_short["results"] if row["configuration"] == f"d8t16_{policy_name}")
        reproduction.append({
            "policy": policy_name,
            "cycle_error_percent": 100 * (current["makespan_cycles"] / reference["makespan_cycles"] - 1),
            "energy_error_percent": 100 * (current["energy_j"] / reference["energy_j"] - 1),
        })
        assert abs(reproduction[-1]["cycle_error_percent"]) < 1e-9
        assert abs(reproduction[-1]["energy_error_percent"]) < 1e-9

    result = {
        "schema": "tvsim.qwen35_pcore_microbatch_dse.v1",
        "scope": {
            "workload": "fixed B=8, Lin=1024; short/mixed/long Lout service traces",
            "hardware_sweep": "P1/P2/P4/P8, one 128x128 SA and 67 P-SRAM banks per core; fixed D8/T16",
            "microbatch_mapping": "each B8 phase is 8/P sequential B=P event-derived phases; no cross-microbatch overlap or extra weight reuse is assumed",
            "prefill_evidence": "new P1/P2/P4 full-vocabulary operation-level anchors; P8 reuses P38/P39; historical P38 single-core LM-head slice is not used",
            "decode_evidence": "new P1/P2/P4 P-only anchors at P49 histories plus two held-out midpoints; P8 and D8/T16 reuse P49",
            "service": "P59 P-only/fixed-PD+Prefill-priority scheduler; common absolute arrivals at four times the P8 Prefill cycles",
            "qos": "p95 TTFT <= 1.05x and p95 TPOT <= 1.10x of each P-count's same-hardware P-only",
            "area": "P SA/vector/SFU/control-RF/SRAM plus D8/T16 audited area; excludes NoC, DMA, PHY, controller and P&R overhead",
            "static_energy": "always-on P-SRAM and D-SRAM/D-tree leakage; no SA/vector/SFU/clock idle power or power gating",
        },
        "area_model": {
            "p": {str(p): audited_p_area(p, calibrations) for p in P_COUNTS},
            "d8t16": d_sample["area"],
            "calibrations": {
                "sram_bank_area_mm2": calibrations.sram_bank_area_mm2,
                "sram_bank_leakage_w": calibrations.sram_bank_leakage_w,
                "dtree_area_mm2": calibrations.dtree_area_mm2,
                "dtree_leakage_w": calibrations.dtree_leakage_w,
                "source_paths": calibrations.source_paths,
            },
        },
        "anchor_histories": histories,
        "event_anchor_coverage": {
            "prefill": 3,
            "decode_including_held_out": 3 * (len(histories) + len(VALIDATION_HISTORIES)),
        },
        "new_event_anchor_counts_this_run": {
            "prefill": new_prefill_anchors,
            "decode_including_held_out": new_decode_anchors,
        },
        "prefill_anchor_summary": {
            str(p): {
                "source": prefill[p]["source"],
                "cycles_per_microbatch": prefill[p]["event"]["makespan_cycles_per_gdn_layer"],
                "dram_bytes_per_microbatch": prefill[p]["event"]["dram_total_bytes"],
                "dynamic_energy_j_per_microbatch": prefill[p]["energy"]["energy_j"] - prefill[p]["energy"]["breakdown_j"]["sram_leakage"],
                "sequential_microbatches_per_b8_phase": BATCH // p,
                "b8_cycles": (BATCH // p) * prefill[p]["event"]["makespan_cycles_per_gdn_layer"],
                "b8_dram_bytes": (BATCH // p) * prefill[p]["event"]["dram_total_bytes"],
                "b8_dynamic_energy_j": (BATCH // p) * (prefill[p]["energy"]["energy_j"] - prefill[p]["energy"]["breakdown_j"]["sram_leakage"]),
            }
            for p in P_COUNTS
        },
        "decode_anchor_summary": {
            str(p): {
                str(history): {
                    "cycles": row["cycles"],
                    "dynamic_energy_j": row["dynamic_energy_j"],
                    "active_energy_j": row["active_energy_j"],
                    "dram_total_bytes": row["dram_total_bytes"],
                }
                for history, row in decode[p].items()
            }
            for p in P_COUNTS
        },
        "validation": validation,
        "p8_p59_short_reproduction": reproduction,
        "scenarios": scenarios,
        "summary": {
            "scenario_count": len(scenarios),
            "selections": {scenario["scenario_id"]: scenario["selection"] for scenario in scenarios},
            "held_out_max_abs_cycle_error_percent": max(abs(row["cycle_error_percent"]) for row in validation),
            "held_out_max_abs_energy_error_percent": max(abs(row["energy_error_percent"]) for row in validation),
        },
        "limitations": [
            "Sequential microbatch composition is not a merged B8 operation-level DAG and assumes no overlap or weight reuse between microbatches",
            "Only P core count is swept; SA count, P/D SRAM capacity, DRAM bandwidth and D hardware are frozen in this phase",
            "P1/P2/P4 Prefill graphs repartition the full logical LM Head; old P38 single-core cases are not full-vocabulary P1 references",
            "Service uses synthetic requests, anchored Decode interpolation and average-bandwidth fluid DRAM rather than a merged multi-request event graph",
            "Area is an LLMCompass/ASAP7/CACTI proxy and omits NoC, DMA, PHY, controller and implementation overhead; it is not total SoC area",
            "All performance, energy, EDP, QoS and area values are model proxies, not silicon measurements or physical signoff",
        ],
    }
    _write(OUTPUT, result)
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
