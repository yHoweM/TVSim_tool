"""P43: single-D-core all-batch D-tree Decode event/energy comparison."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_energy import (
    DECODE_PHYSICAL_BANKS_PER_CORE,
    decode_compute_actions_per_core,
    decode_local_sram_traffic_per_core,
    evaluate_decode_energy,
)
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import (
    TREE_LANES,
    build_dtree_decode_graph,
    independent_dtree_macs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import traffic_contract
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

OUTPUT = Path("model_validation/evidence/tvsim2_qwen35/qwen35_dtree_decode/qwen35_dtree_decode_v1.json")
CASE_DIR = OUTPUT.parent / "cases"
P41_ENERGY = Path("model_validation/evidence/tvsim2_qwen35/qwen35_decode_energy/qwen35_decode_energy_v1.json")
P41_EVENT = Path("model_validation/evidence/tvsim2_qwen35/qwen35_decode_workload_sweep/qwen35_decode_workload_sweep_v1.json")
P40_EVENT = Path("model_validation/evidence/tvsim2_qwen35/qwen35_decode_global/qwen35_decode_global_v1.json")
KIB = 1024
MIB = KIB * KIB
HISTORY = 1024


def configurations() -> list[dict[str, Any]]:
    rows = []
    for batch in (1, 2, 4, 8):
        for trees in (batch, 2 * batch, 4 * batch):
            rows.append({"batch": batch, "trees": trees, "dram": 128})
    rows.append({"batch": 8, "trees": 64, "dram": 128})
    rows.extend(
        {"batch": 8, "trees": trees, "dram": 256}
        for trees in (16, 32)
    )
    for row in rows:
        row["name"] = f"d1_b{row['batch']}_t{row['trees']}_{row['dram'] // 2}GBps"
    return rows


def main() -> None:
    configs = configurations()
    only = os.environ.get("QWEN35_DTREE_ONLY")
    if only:
        configs = [config for config in configs if config["name"] == only]
        if not configs:
            raise ValueError(f"unknown D-tree configuration {only}")
    p_energy = json.loads(P41_ENERGY.read_text())["results"]
    p_rows = {row["configuration"]: row for row in p_energy}
    p_events = json.loads(P41_EVENT.read_text())["results"]
    p_event_rows = {row["configuration"]: row for row in p_events}
    p40_events = json.loads(P40_EVENT.read_text())["results"]
    p40_event_rows = {row["configuration"]: row for row in p40_events}
    nominal = sensitivity_configs()["nominal"]
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for config in configs:
        case_path = CASE_DIR / f"{config['name']}.json"
        if case_path.exists() and not os.environ.get("QWEN35_DTREE_REBUILD"):
            row = json.loads(case_path.read_text())
            rows.append(row)
            print(f"loaded {case_path}", flush=True)
            if only:
                return
            continue
        batch = config["batch"]
        trees = config["trees"]
        graph = build_dtree_decode_graph(batch=batch, history_tokens=HISTORY, trees=trees)
        contract = traffic_contract(graph)
        measured_macs = decode_macs_per_core(graph)
        expected_macs = independent_dtree_macs(batch, HISTORY)
        assert measured_macs["body"] == expected_macs["body"]
        assert measured_macs["lm_head_padded"] == expected_macs["lm_head"]
        result = schedule_global_gdn(
            graph,
            core_count=1,
            delivery="broadcast",
            dram_bytes_per_cycle=config["dram"],
            leaf_fifo_kib=32,
            port_model="1r1w",
            dram_arbitration="round_robin",
        )
        expected_weight = (contract["body_weight_kib"] + contract["lm_head_weight_kib"]) * KIB
        expected_write = (
            contract["checkpoint_write_kib"]
            + contract["gqa_kv_append_kib"]
            + contract["gdn_state_write_kib"]
        ) * KIB
        audit = {
            "expected_dram_weight_bytes": expected_weight,
            "expected_activation_read_bytes": contract["activation_read_kib"] * KIB,
            "expected_gdn_state_read_bytes": contract["gdn_state_read_kib"] * KIB,
            "expected_gqa_kv_read_bytes": contract["gqa_kv_read_kib"] * KIB,
            "expected_write_bytes": expected_write,
            "expected_noc_leaf_bytes": contract["noc_leaf_per_core_kib"] * KIB,
        }
        for result_key, audit_key in (
            ("dram_weight_bytes", "expected_dram_weight_bytes"),
            ("dram_x_bytes", "expected_activation_read_bytes"),
            ("dram_state_read_bytes", "expected_gdn_state_read_bytes"),
            ("dram_kv_read_bytes", "expected_gqa_kv_read_bytes"),
            ("dram_write_bytes", "expected_write_bytes"),
            ("noc_leaf_bytes", "expected_noc_leaf_bytes"),
        ):
            assert result[result_key] == audit[audit_key], (result_key, result[result_key], audit[audit_key])
        cycles = result["makespan_cycles_per_gdn_layer"]
        case = {
            "configuration": config["name"],
            "batch": batch,
            "history_tokens": HISTORY,
            "trees": trees,
            "delivery": "broadcast",
            **result,
            "modeled_decode_step_cycles": cycles,
            "modeled_decode_step_time_s": cycles / FREQUENCY_HZ,
            "traffic_contract_per_core": contract,
            "traffic_audit": audit,
        }
        energy = evaluate_decode_energy(
            case,
            decode_compute_actions_per_core(graph),
            decode_local_sram_traffic_per_core(graph),
            nominal,
            physical_banks_per_core=DECODE_PHYSICAL_BANKS_PER_CORE,
        )
        if config["dram"] == 256:
            p_row = p_rows["8p_broadcast_128GBps"]
            p_event = p40_event_rows["8p_broadcast_128GBps"]
        else:
            p_row = p_rows[f"first_b{batch}_lin1024"]
            p_event = p_event_rows[f"first_b{batch}_lin1024"]
        time_s = cycles / FREQUENCY_HZ
        row = {
            **case,
            "operation_count": len(graph),
            "mac_audit": {"graph": measured_macs, "independent": expected_macs},
            "dtree_peak_macs_per_cycle": TREE_LANES * trees,
            "dtree_end_to_end_utilization": expected_macs["total"] / (cycles * TREE_LANES * trees),
            "dtree_busy_utilization": expected_macs["total"] / (
                result["per_core"][0]["sa_busy_cycles"] * TREE_LANES * trees
            ),
            "modeled_tpot_proxy_s": time_s,
            "modeled_aggregate_tokens_per_second": batch / time_s,
            "energy_model": energy,
            "p_only_comparison": {
                "configuration": p_row["configuration"],
                "speedup": p_row["cycles"] / cycles,
                "energy_reduction_percent": 100 * (1 - energy["energy_j"] / p_row["energy_j"]),
                "energy_per_batch_reduction_percent": 100 * (1 - energy["energy_per_batch_j"] / p_row["energy_per_batch_j"]),
                "edp_per_batch_reduction_percent": 100 * (1 - energy["edp_per_batch_j_s"] / p_row["edp_per_batch_j_s"]),
                "noc_bytes_reduction_percent": 100 * (1 - result["noc_leaf_bytes"] / p_event["noc_leaf_bytes"]),
                "dram_bytes_reduction_percent": 100 * (1 - result["dram_total_bytes"] / p_event["dram_total_bytes"]),
            },
        }
        case_path.write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        print(
            f"{config['name']:25s} cycles={cycles:11d} E={energy['energy_j']:.6f} J "
            f"EDP/B={energy['edp_per_batch_j_s']:.6f} speedup={row['p_only_comparison']['speedup']:.3f}x",
            flush=True,
        )
        if only:
            return

    by_batch: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if row["dram_bytes_per_cycle"] == 128:
            by_batch.setdefault(row["batch"], []).append(row)
    batch_summary = {}
    for batch, candidates in by_batch.items():
        best_cycles = min(row["modeled_decode_step_cycles"] for row in candidates)
        knee = min(
            (row for row in candidates if row["modeled_decode_step_cycles"] <= 1.01 * best_cycles),
            key=lambda row: row["trees"],
        )
        best_edp = min(candidates, key=lambda row: row["energy_model"]["edp_per_batch_j_s"])
        balanced = next(row for row in candidates if row["trees"] == 2 * batch)
        batch_summary[f"B{batch}"] = {
            "best_cycles": best_cycles,
            "smallest_tree_within_1pct_of_best_cycles": knee["trees"],
            "balanced_trees_at_64GBps": 2 * batch,
            "balanced_configuration": balanced["configuration"],
            "balanced_cycles": balanced["modeled_decode_step_cycles"],
            "balanced_speedup_vs_p_only": balanced["p_only_comparison"]["speedup"],
            "balanced_energy_per_batch_j": balanced["energy_model"]["energy_per_batch_j"],
            "balanced_edp_per_batch_j_s": balanced["energy_model"]["edp_per_batch_j_s"],
            "balanced_energy_reduction_vs_p_only_percent": balanced["p_only_comparison"]["energy_per_batch_reduction_percent"],
            "balanced_edp_reduction_vs_p_only_percent": balanced["p_only_comparison"]["edp_per_batch_reduction_percent"],
            "best_edp_configuration_ignoring_tree_area_leakage": best_edp["configuration"],
        }
    result = {
        "schema": "tvsim.qwen35_dtree_decode.v1",
        "scope": {
            "mapping": "one D core, all batches; linear weights shared across batch; per-batch GDN state/GQA KV/vector/attention events",
            "tree": "T independent 64-lane FP8 multiply/BF16-reduction trees, II=1, ASAP7-verified seven-cycle pipeline; short-K outer products packed",
            "lifetime": "per-batch recurrent state store-to-next-load deps and previous-PV-to-next-KV-buffer deps; no B-fold state/KV buffer assumption",
            "memory": "one NoC/DRAM leaf, shared 64 or 128 GB/s, per-core 256-B/cycle NoC/DMA, 32-KiB dual-slot FIFO, 1R1W local banks",
            "energy": "P42 coefficients and 67-bank SRAM leakage; energy/batch divides actual B even though only one D core is active",
            "comparison": "same B/Lin=1024 P-only event and energy rows; P broadcast has B weight leaves, D has one",
            "time_unit": "cycles; seconds explicitly at 500 MHz and single-step proxy only",
        },
        "results": rows,
        "summary": {
            "configurations": len(rows),
            "by_batch": batch_summary,
            "balanced_tree_rule": "64*T/B bytes/cycle matches 64 GB/s at T=2B and 128 GB/s at T=4B",
            "b8_128GBps": [
                {
                    "configuration": row["configuration"],
                    "cycles": row["modeled_decode_step_cycles"],
                    "energy_per_batch_j": row["energy_model"]["energy_per_batch_j"],
                    "edp_per_batch_j_s": row["energy_model"]["edp_per_batch_j_s"],
                }
                for row in rows if row["dram_bytes_per_cycle"] == 256
            ],
            "notes": "Tree area and compute leakage are excluded; the smallest tree at the cycle knee is reported separately from raw modeled EDP",
        },
        "limitations": [
            "P43 uses the ASAP7-verified 7-cycle II=1 tree latency but excludes tree area/leakage from its energy; P45 adds those physical terms. Register-file energy and production-kernel numerics remain open",
            "Sixty-seven SRAM banks are an inherited capacity/leakage proxy; detailed D-SRAM banking and area require a separate DSE",
            "P/D total-chip idle power is not added; comparisons are active Decode-resource models, not full-SoC power",
            "NoC multicast/hop, command-level DRAM, PHY and production-kernel numerics remain abstract",
            "Only history=1024 first cached Decode is scanned; full-Lout, multi-D N partitioning and mixed Prefill/Decode remain subsequent work",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
