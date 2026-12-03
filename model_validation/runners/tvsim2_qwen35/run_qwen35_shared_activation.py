"""P47: explicit shared-activation producer writes, address map and 1RW replay."""
from __future__ import annotations

import json
import os
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import evaluate_dtree_physical, load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import (
    add_shared_activation_stores,
    expected_shared_store_events,
    expected_shared_write_kib,
    shared_activation_contract,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_partition import configurations
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P44 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_partition/qwen35_dtree_partition_v1.json"
P46 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_1rw/qwen35_dtree_1rw_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_shared_activation/qwen35_shared_activation_v1.json"
CASE_DIR = OUTPUT.parent / "cases"


def main() -> None:
    p44_rows = {row["configuration"]: row for row in json.loads(P44.read_text(encoding="utf-8"))["results"]}
    p46_rows = {row["configuration"]: row for row in json.loads(P46.read_text(encoding="utf-8"))["results"]}
    calibrations = load_physical_calibrations(ROOT)
    coefficients = p44_rows["d1_b8_t16_explicit_64GBps"]["energy_model"]["coefficients"]
    configs = configurations()
    only = os.environ.get("QWEN35_SHARED_ACTIVATION_ONLY")
    if only:
        configs = [config for config in configs if config["name"] == only]
        if not configs:
            raise ValueError(f"unknown shared-activation configuration {only}")
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for config in configs:
        name = config["name"]
        case_path = CASE_DIR / f"{name}.json"
        if case_path.exists() and not os.environ.get("QWEN35_SHARED_ACTIVATION_REBUILD"):
            rows.append(json.loads(case_path.read_text(encoding="utf-8")))
            print(f"loaded {case_path}", flush=True)
            continue
        source = p44_rows[name]
        graph = build_dtree_partition_graph(
            batch=config["batch"], history_tokens=1024, trees_per_core=config["trees"],
            core_count=config["cores"], activation_model=config["activation"],
        )
        graph = add_shared_activation_stores(graph, config["batch"])
        shared = shared_activation_contract(graph)
        if config["activation"] == "explicit":
            assert shared["read_bytes"] == source["noc_activation_bytes"]
            assert shared["write_bytes"] == expected_shared_write_kib(config["batch"]) * 1024
            assert shared["producer_store_events"] == expected_shared_store_events(config["batch"])
        else:
            assert shared["total_bytes"] == 0
        event = schedule_dtree_partition(
            graph, core_count=config["cores"], dram_bytes_per_cycle=128,
            activation_bytes_per_cycle=256, leaf_fifo_kib=32, port_model="1rw",
        )
        assert event["dram_total_bytes"] == source["dram_total_bytes"]
        assert event["noc_external_bytes"] == source["noc_external_bytes"]
        assert event["shared_activation_read_bytes"] == shared["read_bytes"]
        assert event["shared_activation_write_bytes"] == shared["write_bytes"]
        assert event["shared_activation_bank_read_bytes"] == shared["bank_read_bytes"]
        assert event["shared_activation_bank_write_bytes"] == shared["bank_write_bytes"]
        assert event["noc_activation_bytes"] == shared["total_bytes"]

        # P44 already charges activation-read NoC and consumer-local writes.
        # P47 adds producer-write NoC, shared-bank reads/writes, and the local
        # producer-output reads that feed each shared store event.
        extra = {
            "noc_producer_write": shared["write_bytes"] * coefficients["noc_leaf_pj_per_byte"] * 1e-12,
            "shared_sram_read": shared["read_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
            "shared_sram_write": shared["write_bytes"] * coefficients["sram_write_pj_per_byte"] * 1e-12,
            "producer_local_read": shared["write_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
        }
        old_energy = {
            **source["energy_model"],
            "dynamic_energy_j": source["energy_model"]["dynamic_energy_j"] + sum(extra.values()),
        }
        cycles = event["makespan_cycles_per_gdn_layer"]
        case = {
            **source, **event,
            "modeled_decode_step_cycles": cycles,
            "modeled_decode_step_time_s": cycles / FREQUENCY_HZ,
            "energy_model": old_energy,
        }
        row = evaluate_dtree_physical(case, calibrations)
        row["shared_activation"] = shared
        row["shared_activation_extra_dynamic_energy_j"] = dict(extra)
        row["shared_activation_extra_dynamic_energy_total_j"] = sum(extra.values())
        reference = p46_rows[name]
        row["comparison_vs_p46_without_producer_writes"] = {
            "cycle_ratio": cycles / reference["cycles"],
            "cycle_change_percent": 100 * (cycles / reference["cycles"] - 1),
            "energy_change_percent": 100 * (row["energy_j"] / reference["energy_j"] - 1),
            "active_edp_ratio": row["edp_per_batch_j_s"] / reference["edp_per_batch_j_s"],
            "with_p8_idle_edp_ratio": (
                row["edp_per_batch_with_p8_idle_sram_leakage_j_s"]
                / reference["edp_per_batch_with_p8_idle_sram_leakage_j_s"]
            ),
            "area_mm2_unchanged": row["area"]["total_mm2"],
        }
        case_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        rows.append(row)
        print(
            f"{name:38s} cycles={cycles:11d} delta={row['comparison_vs_p46_without_producer_writes']['cycle_change_percent']:7.3f}% "
            f"E/B={row['energy_per_batch_j']:.6f} J idleEDP/B={row['edp_per_batch_with_p8_idle_sram_leakage_j_s']:.6f} J.s",
            flush=True,
        )
    if only:
        return

    summary = {"configurations": len(rows), "by_batch": {}}
    for batch in sorted({row["batch"] for row in rows}):
        explicit = [row for row in rows if row["batch"] == batch and row["activation_model"] == "explicit"]
        ordered_energy = sorted(explicit, key=lambda row: row["energy_per_batch_j"])
        ordered_active = sorted(explicit, key=lambda row: row["edp_per_batch_j_s"])
        ordered_idle = sorted(explicit, key=lambda row: row["edp_per_batch_with_p8_idle_sram_leakage_j_s"])
        summary["by_batch"][f"B{batch}"] = {
            "cycles": {row["configuration"]: row["cycles"] for row in explicit},
            "energy_ranking": [row["configuration"] for row in ordered_energy],
            "active_edp_ranking": [row["configuration"] for row in ordered_active],
            "with_p8_idle_edp_ranking": [row["configuration"] for row in ordered_idle],
            "lowest_energy_configuration": ordered_energy[0]["configuration"],
            "best_active_edp_configuration": ordered_active[0]["configuration"],
            "best_with_p8_idle_edp_configuration": ordered_idle[0]["configuration"],
        }
    result = {
        "schema": "tvsim.qwen35_shared_activation.v1",
        "sources": {"p44_dynamic_energy": str(P44.relative_to(ROOT)), "p46_1rw_timing": str(P46.relative_to(ROOT))},
        "scope": {
            "events": "one producer write per actual explicit-input source; each consumer read depends on all of its producer writes",
            "address_map": "128-B interleaving across four 64-KiB 1RW banks; fixed 224-KiB used map inside the provisioned 256 KiB",
            "arbitration": "one serialized 256-B/cycle shared read/write stream; no same-cycle shared-store read/write",
            "energy": "P44 dynamic energy plus producer-write NoC, shared SRAM read/write and producer-local reads; static leakage uses P47 cycles",
            "time_unit": "cycles; seconds explicitly at 500 MHz and single-step proxy only",
        },
        "results": rows,
        "summary": summary,
        "limitations": [
            "Only producers of explicit linear inputs are materialized; other cross-core GDN/GQA macro-op traffic remains abstract",
            "Address reuse is protected by existing layer/checkpoint/FFN dependencies; this is not a general dynamic SRAM allocator",
            "The shared transport is a conservative half-duplex operation-level proxy, not beat-level NoC or cycle-accurate SRAM RTL",
            "Only D-tree static compute leakage is included; vector/SFU/clock and full-SoC idle power remain open",
            "Only history=1024 first cached Decode is covered; full Lout and mixed Prefill/Decode service remain subsequent work",
        ],
    }
    assert len(rows) == 32
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
