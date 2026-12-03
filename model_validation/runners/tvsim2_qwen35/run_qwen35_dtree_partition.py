"""P44: multi-D N/head partitioning with ideal/explicit activation delivery."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import (
    TREE_LANES,
    independent_dtree_macs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_energy import (
    evaluate_dtree_partition_energy,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import (
    build_dtree_partition_graph,
    partition_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

OUTPUT = Path("model_validation/evidence/tvsim2_qwen35/qwen35_dtree_partition/qwen35_dtree_partition_v1.json")
CASE_DIR = OUTPUT.parent / "cases"
P41_ENERGY = Path("model_validation/evidence/tvsim2_qwen35/qwen35_decode_energy/qwen35_decode_energy_v1.json")
KIB = 1024
MIB = KIB * KIB
HISTORY = 1024


def configurations() -> list[dict[str, Any]]:
    rows = []
    for batch in (1, 2, 4, 8):
        for cores in (1, 2, 4, 8):
            for activation in ("ideal", "explicit"):
                rows.append(
                    {
                        "batch": batch,
                        "cores": cores,
                        "trees": 2 * batch,
                        "activation": activation,
                        "name": f"d{cores}_b{batch}_t{2 * batch}_{activation}_64GBps",
                    }
                )
    return rows


def _traffic_audit(contract: dict[str, int], batch: int) -> dict[str, int]:
    expected_activation = batch * ((11160 - 1024 + 1940) * 4 + 1024 * 12)
    assert contract["linear_activation_input_kib"] in {0, expected_activation}
    return {
        "expected_dram_weight_bytes": (contract["body_weight_kib"] + contract["lm_head_weight_kib"]) * KIB,
        "expected_activation_read_bytes": contract["activation_read_kib"] * KIB,
        "expected_gdn_state_read_bytes": 24 * 2072 * batch * KIB,
        "expected_gqa_kv_read_bytes": 16 * 1024 * batch * KIB,
        "expected_write_bytes": (
            contract["checkpoint_write_kib"]
            + contract["gqa_kv_append_kib"]
            + contract["gdn_state_write_kib"]
        ) * KIB,
        "expected_noc_external_bytes": contract["external_noc_leaf_kib"] * KIB,
        "expected_noc_activation_bytes": contract["linear_activation_input_kib"] * KIB,
    }


def main() -> None:
    configs = configurations()
    only = os.environ.get("QWEN35_DTREE_PARTITION_ONLY")
    batch_filter = os.environ.get("QWEN35_DTREE_PARTITION_BATCH")
    if batch_filter:
        configs = [config for config in configs if config["batch"] == int(batch_filter)]
    if only:
        configs = [config for config in configs if config["name"] == only]
        if not configs:
            raise ValueError(f"unknown partition configuration {only}")
    p_energy = json.loads(P41_ENERGY.read_text())["results"]
    p_rows = {row["configuration"]: row for row in p_energy}
    nominal = sensitivity_configs()["nominal"]
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for config in configs:
        case_path = CASE_DIR / f"{config['name']}.json"
        if case_path.exists() and not os.environ.get("QWEN35_DTREE_PARTITION_REBUILD"):
            row = json.loads(case_path.read_text())
            rows.append(row)
            print(f"loaded {case_path}", flush=True)
            if only:
                return
            continue
        batch = config["batch"]
        cores = config["cores"]
        trees = config["trees"]
        graph = build_dtree_partition_graph(
            batch=batch,
            history_tokens=HISTORY,
            trees_per_core=trees,
            core_count=cores,
            activation_model=config["activation"],
        )
        contract = partition_traffic_contract(graph)
        measured_macs = decode_macs_per_core(graph)
        expected_macs = independent_dtree_macs(batch, HISTORY)
        assert measured_macs["body"] == expected_macs["body"]
        assert measured_macs["lm_head_padded"] == expected_macs["lm_head"]
        result = schedule_dtree_partition(
            graph,
            core_count=cores,
            dram_bytes_per_cycle=128,
            activation_bytes_per_cycle=256,
            leaf_fifo_kib=32,
            port_model="1r1w",
        )
        audit = _traffic_audit(contract, batch)
        for result_key, audit_key in (
            ("dram_weight_bytes", "expected_dram_weight_bytes"),
            ("dram_x_bytes", "expected_activation_read_bytes"),
            ("dram_state_read_bytes", "expected_gdn_state_read_bytes"),
            ("dram_kv_read_bytes", "expected_gqa_kv_read_bytes"),
            ("dram_write_bytes", "expected_write_bytes"),
            ("noc_external_bytes", "expected_noc_external_bytes"),
            ("noc_activation_bytes", "expected_noc_activation_bytes"),
        ):
            assert result[result_key] == audit[audit_key], (result_key, result[result_key], audit[audit_key])
        cycles = result["makespan_cycles_per_gdn_layer"]
        time_s = cycles / FREQUENCY_HZ
        case = {
            "configuration": config["name"],
            "batch": batch,
            "history_tokens": HISTORY,
            "trees_per_core": trees,
            "activation_model": config["activation"],
            **result,
            "modeled_decode_step_cycles": cycles,
            "modeled_decode_step_time_s": time_s,
            "modeled_tpot_proxy_s": time_s,
            "modeled_aggregate_tokens_per_second": batch / time_s,
            "traffic_contract_total": contract,
            "traffic_audit": audit,
        }
        energy = evaluate_dtree_partition_energy(case, graph, nominal)
        p_row = p_rows[f"first_b{batch}_lin1024"]
        per_core_utilization = [
            {
                "core": core["core"],
                "mac_count": core["mac_count"],
                "end_to_end_utilization": core["mac_count"] / (cycles * TREE_LANES * trees),
                "busy_service_utilization": core["mac_count"] / (core["sa_busy_cycles"] * TREE_LANES * trees),
            }
            for core in result["per_core"]
        ]
        row = {
            **case,
            "mac_audit": {"graph": measured_macs, "independent": expected_macs},
            "aggregate_dtree_peak_macs_per_cycle": cores * TREE_LANES * trees,
            "dtree_end_to_end_utilization": expected_macs["total"] / (cycles * cores * TREE_LANES * trees),
            "per_core_dtree_utilization": per_core_utilization,
            "energy_model": energy,
            "p_only_comparison": {
                "configuration": p_row["configuration"],
                "speedup": p_row["cycles"] / cycles,
                "energy_per_batch_reduction_percent": 100 * (1 - energy["energy_per_batch_j"] / p_row["energy_per_batch_j"]),
                "edp_per_batch_reduction_percent": 100 * (1 - energy["edp_per_batch_j_s"] / p_row["edp_per_batch_j_s"]),
                "energy_per_batch_reduction_with_p8_idle_sram_percent": 100 * (
                    1 - energy["energy_per_batch_with_p8_idle_sram_leakage_j"] / p_row["energy_per_batch_j"]
                ),
                "edp_per_batch_reduction_with_p8_idle_sram_percent": 100 * (
                    1 - energy["edp_per_batch_with_p8_idle_sram_leakage_j_s"] / p_row["edp_per_batch_j_s"]
                ),
            },
        }
        case_path.write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        print(
            f"{config['name']:38s} cycles={cycles:11d} E/B={energy['energy_per_batch_j']:.6f} J "
            f"EDP/B={energy['edp_per_batch_j_s']:.6f} spread={result['completion_spread_cycles']}",
            flush=True,
        )
        if only:
            return

    by_name = {row["configuration"]: row["modeled_decode_step_cycles"] for row in rows}
    for row in rows:
        ideal_name = row["configuration"].replace("_explicit_", "_ideal_")
        d1_name = row["configuration"].replace(f"d{row['core_count']}_", "d1_", 1)
        row["partition_comparison"] = {
            "explicit_over_ideal_cycle_ratio": row["modeled_decode_step_cycles"] / by_name[ideal_name],
            "speedup_vs_same_activation_d1": by_name[d1_name] / row["modeled_decode_step_cycles"],
        }
        (CASE_DIR / f"{row['configuration']}.json").write_text(json.dumps(row, indent=2) + "\n")

    summary: dict[str, Any] = {"configurations": len(rows), "by_batch": {}}
    for batch in sorted({row["batch"] for row in rows}):
        batch_rows = [row for row in rows if row["batch"] == batch]
        summary["by_batch"][f"B{batch}"] = {
            "cycles": {row["configuration"]: row["modeled_decode_step_cycles"] for row in batch_rows},
            "best_cycles_configuration": min(batch_rows, key=lambda row: row["modeled_decode_step_cycles"])["configuration"],
            "best_edp_per_batch_configuration": min(batch_rows, key=lambda row: row["energy_model"]["edp_per_batch_j_s"])["configuration"],
            "lowest_energy_per_batch_configuration": min(batch_rows, key=lambda row: row["energy_model"]["energy_per_batch_j"])["configuration"],
            "best_edp_with_p8_idle_sram_configuration": min(
                batch_rows,
                key=lambda row: row["energy_model"]["edp_per_batch_with_p8_idle_sram_leakage_j_s"],
            )["configuration"],
        }
    result = {
        "schema": "tvsim.qwen35_dtree_partition.v1",
        "scope": {
            "mapping": "D1/D2/D4/D8; linear and LM N tiles round-robin; all B per linear tile; GDN/GQA heads and GDN state partitioned; no partial-sum reduction",
            "activation": "ideal adds no tile-input interconnect cost; explicit adds one full-B input delivery per linear tile through a shared 256-B/cycle activation-store/NoC proxy",
            "timing": "global cross-core event dependencies; shared DRAM occupied for raw transfer only, with independent D-tree compute and consumer-limited leaf service",
            "memory": "64 GB/s shared DRAM, per-core 256-B/cycle weight NoC/DMA, 32-KiB dual-slot FIFO and 1R1W local banks",
            "energy": "P42 action coefficients, actual aggregate traffic and 67 SRAM banks per D core; not silicon measurements",
            "time_unit": "cycles; seconds explicitly at 500 MHz and single-step proxy only",
        },
        "results": rows,
        "summary": summary,
        "limitations": [
            "The explicit activation model is a shared-store/NoC traffic proxy, not a closed SRAM capacity, banking or topology design",
            "Ideal activation is a lower bound and must not be presented as an implementable multi-core architecture",
            "Raw DRAM transfer occupancy and operation-level compute overlap are approximations, not command-level memory or beat-level NoC simulation",
            "D-tree area, compute leakage, D-SRAM banking and P/D whole-chip idle power remain open; more D cores are not automatically superior",
            "Only history=1024 first cached Decode is modeled; full-Lout integration and mixed Prefill/Decode service remain subsequent work",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
