"""P63: SA-per-P-core DSE with real multi-slot operation-level event anchors.

SA=2 adds a second SA slot but keeps the P38/P40 shared weight bank, NoC leaf,
DMA stream and 67-bank capacity.  It therefore cannot obtain an ideal 2x
speedup by construction.  New SA=2 anchors cover P1/P4/P8; all SA=1 rows reuse
P60/P62.  D4/T8 and D8/T16 bracket the current D candidates.
"""
from __future__ import annotations

import json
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
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import MixedServiceScheduler, PhaseCost
from model_validation.runners.tvsim2_qwen35.qwen35_pcore_physical import audited_p_area
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import (
    compute_actions_per_core,
    evaluate_prefill_energy,
    local_sram_traffic_per_core,
    sensitivity_configs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import (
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
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_dtree_qos_pareto import _selected_d_anchors
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import (
    _is_dominated,
    _map,
    _write,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_global import (
    traffic_contract as prefill_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler import TPOT_LIMIT, TTFT_LIMIT

ROOT = Path(__file__).resolve().parents[3]
P49 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json"
P58 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_d4_tree_count_dse/qwen35_d4_tree_count_dse_v1.json"
P60 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"
P62 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto_full/qwen35_pcore_dtree_qos_pareto_full_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json"
ANCHOR_DIR = OUTPUT.parent / "anchors"
P_COUNTS = (1, 2, 4, 8)
SA2_P_COUNTS = (1, 4, 8)
D_HARDWARE = (("d4t8", "d4", 8), ("d8t16", "d8", 16))
KIB = 1024


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_prefill_sa2(p_cores: int, graph: list[dict[str, Any]], nominal) -> dict[str, Any]:
    path = ANCHOR_DIR / f"prefill_p{p_cores}_sa2.json"
    if path.exists():
        return _load(path)
    event = schedule_global_gdn(
        graph,
        core_count=p_cores,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
        dram_arbitration="round_robin",
        sa_count=2,
    )
    cycles = event["makespan_cycles_per_gdn_layer"]
    case = {
        "configuration": f"p{p_cores}_sa2_full_h_broadcast_64GBps_2group",
        "core_count": p_cores,
        "physical_capacity": prefill_physical_capacity_kib(2, "full_h"),
        **event,
        "modeled_first_token_cycles": cycles,
    }
    contract = prefill_traffic_contract(graph)
    assert event["dram_weight_bytes"] == (
        contract["body_weight_kib"] + p_cores * contract["lm_head_weight_kib"]
    ) * KIB
    assert event["dram_x_bytes"] == p_cores * contract["activation_read_kib"] * KIB
    assert event["dram_write_bytes"] == p_cores * KIB * (
        contract["checkpoint_write_kib"]
        + contract["kv_write_kib"]
        + contract["gdn_state_write_kib"]
    )
    assert event["noc_leaf_bytes"] == p_cores * contract["noc_leaf_per_core_kib"] * KIB
    energy = evaluate_prefill_energy(
        case,
        compute_actions_per_core(graph),
        local_sram_traffic_per_core(graph),
        nominal,
    )
    row = {
        "p_cores": p_cores,
        "sa_count": 2,
        "event": event,
        "energy": energy,
        "traffic_contract_per_core": contract,
        "source": "new P63 operation-level event replay with two SA slots and shared banks",
    }
    _write(path, row)
    print(f"prefill P{p_cores} SA2: cycles={cycles}", flush=True)
    return row


def run_decode_sa2(p_cores: int, history: int, nominal) -> dict[str, Any]:
    path = ANCHOR_DIR / f"decode_p{p_cores}_sa2_h{history}.json"
    if path.exists():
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
        sa_count=2,
    )
    cycles = event["makespan_cycles_per_gdn_layer"]
    case = {
        "configuration": f"p{p_cores}_sa2_b{p_cores}_h{history}",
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
        "sa_count": 2,
        "history_tokens": history,
        "cycles": cycles,
        "dynamic_energy_j": energy["dynamic_energy_j"],
        "active_energy_j": energy["energy_j"],
        "dram_total_bytes": event["dram_total_bytes"],
        "noc_leaf_bytes": event["noc_leaf_bytes"],
        "mac_audit": {"graph": measured, "independent": independent},
        "energy_breakdown_j": energy["breakdown_j"],
        "source": "new P63 operation-level event replay with two SA slots and shared banks",
    }
    _write(path, row)
    print(f"decode P{p_cores} SA2 h={history}: cycles={cycles}", flush=True)
    return row


def _prefill_summary(row: dict[str, Any]) -> dict[str, Any]:
    p = row["p_cores"]
    dynamic = row["energy"]["energy_j"] - row["energy"]["breakdown_j"]["sram_leakage"]
    return {
        "cycles_per_microbatch": row["event"]["makespan_cycles_per_gdn_layer"],
        "dram_bytes_per_microbatch": row["event"]["dram_total_bytes"],
        "dynamic_energy_j_per_microbatch": dynamic,
        "b8_cycles": (8 // p) * row["event"]["makespan_cycles_per_gdn_layer"],
        "b8_dram_bytes": (8 // p) * row["event"]["dram_total_bytes"],
        "b8_dynamic_energy_j": (8 // p) * dynamic,
    }


def _decode_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "cycles": row["cycles"],
        "dynamic_energy_j": row["dynamic_energy_j"],
        "active_energy_j": row["active_energy_j"],
        "dram_total_bytes": row["dram_total_bytes"],
        "noc_leaf_bytes": row["noc_leaf_bytes"],
    }


def main() -> None:
    p49 = _load(P49)
    p58 = _load(P58)
    p60 = _load(P60)
    p62 = _load(P62)
    nominal = sensitivity_configs()["nominal"]
    histories = anchor_histories()
    prefill_sa2 = {}
    decode_sa2 = {}
    for p_cores in SA2_P_COUNTS:
        graph = build_qwen35_prefill_graph(
            vector_lanes=256,
            group_buffers=2,
            ffn_mode="full_h",
            lm_head_core_count=p_cores,
            lm_head_active_batch=p_cores,
        )
        prefill_sa2[p_cores] = run_prefill_sa2(p_cores, graph, nominal)
        decode_sa2[p_cores] = {
            history: run_decode_sa2(p_cores, history, nominal) for history in histories
        }

    prefill = {1: {}, 2: {}}
    decode = {1: {}, 2: {}}
    for p_cores in P_COUNTS:
        prefill[1][p_cores] = p60["prefill_anchor_summary"][str(p_cores)]
        decode[1][p_cores] = {
            int(history): row
            for history, row in p60["decode_anchor_summary"][str(p_cores)].items()
        }
    for p_cores in SA2_P_COUNTS:
        prefill[2][p_cores] = _prefill_summary(prefill_sa2[p_cores])
        decode[2][p_cores] = {
            history: _decode_summary(row) for history, row in decode_sa2[p_cores].items()
        }
        assert prefill[2][p_cores]["dram_bytes_per_microbatch"] == prefill[1][p_cores]["dram_bytes_per_microbatch"]
        assert abs(prefill[2][p_cores]["dynamic_energy_j_per_microbatch"] - prefill[1][p_cores]["dynamic_energy_j_per_microbatch"]) <= 1e-12 * prefill[1][p_cores]["dynamic_energy_j_per_microbatch"]
        assert prefill[2][p_cores]["cycles_per_microbatch"] >= 0.5 * prefill[1][p_cores]["cycles_per_microbatch"]
        for history in histories:
            assert decode[2][p_cores][history]["dram_total_bytes"] == decode[1][p_cores][history]["dram_total_bytes"]
            assert abs(decode[2][p_cores][history]["dynamic_energy_j"] - decode[1][p_cores][history]["dynamic_energy_j"]) <= 1e-12 * decode[1][p_cores][history]["dynamic_energy_j"]
            assert decode[2][p_cores][history]["cycles"] >= 0.5 * decode[1][p_cores][history]["cycles"]

    validation = []
    for p_cores in SA2_P_COUNTS:
        cycle_map = _map(decode[2][p_cores], "cycles")
        energy_map = _map(decode[2][p_cores], "active_energy_j")
        for history in VALIDATION_HISTORIES:
            actual = run_decode_sa2(p_cores, history, nominal)
            predicted_cycles = interpolate(cycle_map, history)
            predicted_energy = interpolate(energy_map, history)
            validation.append({
                "p_cores": p_cores,
                "sa_count": 2,
                "history_tokens": history,
                "actual_cycles": actual["cycles"],
                "predicted_cycles": predicted_cycles,
                "cycle_error_percent": 100 * (predicted_cycles / actual["cycles"] - 1),
                "actual_active_energy_j": actual["active_energy_j"],
                "predicted_active_energy_j": predicted_energy,
                "energy_error_percent": 100 * (predicted_energy / actual["active_energy_j"] - 1),
            })

    calibrations = load_physical_calibrations(ROOT)
    d_anchor_sets = {}
    for name, mode, trees in D_HARDWARE:
        selected, _ = _selected_d_anchors(p49, {}, p58, mode, trees)
        d_anchor_sets[name] = selected
    common_prefill_cycles = prefill[1][8]["cycles_per_microbatch"]
    scenarios = []
    for mix_name, louts in LOUT_MIXES.items():
        requests = sweep_trace(louts, 4, common_prefill_cycles)
        rows = []
        for p_cores in P_COUNTS:
            sa_counts = (1, 2) if p_cores in SA2_P_COUNTS else (1,)
            for sa_count in sa_counts:
                prefill_cost = PhaseCost(
                    cycles=prefill[sa_count][p_cores]["b8_cycles"],
                    dram_bytes=prefill[sa_count][p_cores]["b8_dram_bytes"],
                    dynamic_energy_j=prefill[sa_count][p_cores]["b8_dynamic_energy_j"],
                )
                p_static_w = p_cores * 67 * calibrations.sram_bank_leakage_w
                p_area = audited_p_area(p_cores, calibrations, sa_count)["total_mm2"]
                p_anchors = decode[sa_count][p_cores]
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
                        p_anchors=p_anchors,
                        d_anchors=d_anchors,
                        passes=passes,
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
                            "configuration": f"p{p_cores}_sa{sa_count}_{d_name}_{policy_name}",
                            "p_cores": p_cores,
                            "sa_count": sa_count,
                            "d_hardware": d_name,
                            "p_area_mm2": p_area,
                            "d_area_mm2": d_area,
                            "audited_pd_area_mm2": p_area + d_area,
                        })
                        rows.append(row)
        for p_cores in P_COUNTS:
            sa_counts = (1, 2) if p_cores in SA2_P_COUNTS else (1,)
            for sa_count in sa_counts:
                for d_name, _, _ in D_HARDWARE:
                    prefix = f"p{p_cores}_sa{sa_count}_{d_name}"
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

    reproduction = []
    for scenario in scenarios:
        reference_scenario = next(
            item for item in p62["scenarios"] if item["lout_mix"] == scenario["lout_mix"]
        )
        for current in (row for row in scenario["results"] if row["sa_count"] == 1):
            reference_name = current["configuration"].replace("_sa1", "")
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
        "schema": "tvsim.qwen35_sa_count_dse.v1",
        "scope": {
            "event_evidence": "new SA=2 P1/P4/P8 Prefill and 17-history Decode anchors plus two held-out midpoints; SA=1 reuses P60/P62",
            "multi_sa_contract": "two independent SA slots per selected P core, with unchanged shared weight bank, NoC leaf, DMA stream and 67-bank SRAM capacity",
            "matrix": "P1/P2/P4/P8 SA1 plus P1/P4/P8 SA2, D4/T8 and D8/T16, P-only/fixed PD, three Lout mixes; 84 rows",
            "area": "SA count scales the existing LLMCompass SA area proxy; SRAM organization and capacity are unchanged",
            "energy": "identical operation/byte coefficients; only timing-dependent P-SRAM and D static energy changes with SA count; SA/vector/SFU idle power is excluded",
            "qos": "p95 TTFT <= 1.05x and p95 TPOT <= 1.10x of each P/SA/D configuration's same-hardware P-only",
        },
        "event_anchor_coverage": {
            "prefill_sa2": 3,
            "decode_sa2_including_held_out": 3 * (len(histories) + len(VALIDATION_HISTORIES)),
        },
        "prefill_anchor_summary": {
            f"p{p}_sa{sa}": prefill[sa][p]
            for p in P_COUNTS for sa in ((1, 2) if p in SA2_P_COUNTS else (1,))
        },
        "decode_anchor_summary": {
            f"p{p}_sa{sa}": {
                str(history): row for history, row in decode[sa][p].items()
            }
            for p in P_COUNTS for sa in ((1, 2) if p in SA2_P_COUNTS else (1,))
        },
        "validation": validation,
        "p62_sa1_reproduction": reproduction,
        "area_model": {
            f"p{p}_sa{sa}": audited_p_area(p, calibrations, sa)
            for p in P_COUNTS for sa in ((1, 2) if p in SA2_P_COUNTS else (1,))
        },
        "scenarios": scenarios,
        "summary": {
            "rows_per_scenario": len(scenarios[0]["results"]),
            "selections": {scenario["scenario_id"]: scenario["selection"] for scenario in scenarios},
            "held_out_max_abs_cycle_error_percent": max(abs(row["cycle_error_percent"]) for row in validation),
            "held_out_max_abs_energy_error_percent": max(abs(row["energy_error_percent"]) for row in validation),
            "prefill_microbatch_speedup_sa2_over_sa1": {
                str(p): prefill[1][p]["cycles_per_microbatch"] / prefill[2][p]["cycles_per_microbatch"]
                for p in SA2_P_COUNTS
            },
            "decode_h1024_speedup_sa2_over_sa1": {
                str(p): decode[1][p][1024]["cycles"] / decode[2][p][1024]["cycles"]
                for p in SA2_P_COUNTS
            },
        },
        "limitations": [
            "SA=2 shares the original weight bank and external delivery resources; duplicated weight banks, wider NoC and extra SRAM ports are not modeled",
            "Only P1/P4/P8 have SA=2 anchors; P2 is an SA=1 reference, and D8/T8 is not included in this phase",
            "SA dynamic actions and bytes are unchanged by construction; SA leakage/idle power and additional wiring energy are not calibrated",
            "Sequential microbatch, Decode interpolation, synthetic trace, fluid DRAM and all P60 area/energy exclusions remain",
            "All results are model proxies, not silicon measurements, physical signoff or global optima",
        ],
    }
    _write(OUTPUT, result)
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
