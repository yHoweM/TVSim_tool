"""P46: port-consistent 1RW multi-D event timing and physical accounting."""
from __future__ import annotations

import json
import os
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    evaluate_dtree_physical,
    load_physical_calibrations,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_partition import configurations
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P44 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_partition/qwen35_dtree_partition_v1.json"
P45 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_physical/qwen35_dtree_physical_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_1rw/qwen35_dtree_1rw_v1.json"
CASE_DIR = OUTPUT.parent / "cases"


def main() -> None:
    p44_rows = {row["configuration"]: row for row in json.loads(P44.read_text(encoding="utf-8"))["results"]}
    p45_rows = {row["configuration"]: row for row in json.loads(P45.read_text(encoding="utf-8"))["results"]}
    calibrations = load_physical_calibrations(ROOT)
    configs = configurations()
    only = os.environ.get("QWEN35_DTREE_1RW_ONLY")
    if only:
        configs = [config for config in configs if config["name"] == only]
        if not configs:
            raise ValueError(f"unknown 1RW configuration {only}")
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for config in configs:
        name = config["name"]
        case_path = CASE_DIR / f"{name}.json"
        if case_path.exists() and not os.environ.get("QWEN35_DTREE_1RW_REBUILD"):
            row = json.loads(case_path.read_text(encoding="utf-8"))
            rows.append(row)
            print(f"loaded {case_path}", flush=True)
            continue
        source = p44_rows[name]
        graph = build_dtree_partition_graph(
            batch=config["batch"],
            history_tokens=1024,
            trees_per_core=config["trees"],
            core_count=config["cores"],
            activation_model=config["activation"],
        )
        event = schedule_dtree_partition(
            graph,
            core_count=config["cores"],
            dram_bytes_per_cycle=128,
            activation_bytes_per_cycle=256,
            leaf_fifo_kib=32,
            port_model="1rw",
        )
        assert event["dram_total_bytes"] == source["dram_total_bytes"]
        assert event["noc_leaf_bytes"] == source["noc_leaf_bytes"]
        cycles = event["makespan_cycles_per_gdn_layer"]
        case = {
            **source,
            **event,
            "modeled_decode_step_cycles": cycles,
            "modeled_decode_step_time_s": cycles / FREQUENCY_HZ,
            "modeled_tpot_proxy_s": cycles / FREQUENCY_HZ,
            "modeled_aggregate_tokens_per_second": config["batch"] * FREQUENCY_HZ / cycles,
            # Dynamic actions and traffic are unchanged.  evaluate_dtree_physical
            # removes this old leakage and integrates static terms over 1RW time.
            "energy_model": source["energy_model"],
        }
        row = evaluate_dtree_physical(case, calibrations)
        reference = p45_rows[name]
        row["comparison_vs_1r1w_p45"] = {
            "reference_configuration": reference["configuration"],
            "cycle_ratio": cycles / reference["cycles"],
            "cycle_change_percent": 100 * (cycles / reference["cycles"] - 1),
            "active_edp_ratio": row["edp_per_batch_j_s"] / reference["edp_per_batch_j_s"],
            "with_p8_idle_edp_ratio": (
                row["edp_per_batch_with_p8_idle_sram_leakage_j_s"]
                / reference["edp_per_batch_with_p8_idle_sram_leakage_j_s"]
            ),
            "area_mm2_unchanged": row["area"]["total_mm2"],
        }
        row["port_alignment"] = {
            "event_local_banks": "1rw",
            "physical_sram_bank": "64kib_1024b_1RW",
            "closed": True,
        }
        case_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        rows.append(row)
        print(
            f"{name:38s} cycles={cycles:11d} delta={row['comparison_vs_1r1w_p45']['cycle_change_percent']:7.3f}% "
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
        ordered_area = sorted(explicit, key=lambda row: row["area"]["total_mm2"])
        summary["by_batch"][f"B{batch}"] = {
            "cycles": {row["configuration"]: row["cycles"] for row in explicit},
            "energy_ranking": [row["configuration"] for row in ordered_energy],
            "active_edp_ranking": [row["configuration"] for row in ordered_active],
            "with_p8_idle_edp_ranking": [row["configuration"] for row in ordered_idle],
            "area_ranking": [row["configuration"] for row in ordered_area],
            "lowest_energy_configuration": ordered_energy[0]["configuration"],
            "best_active_edp_configuration": ordered_active[0]["configuration"],
            "best_with_p8_idle_edp_configuration": ordered_idle[0]["configuration"],
            "smallest_area_configuration": ordered_area[0]["configuration"],
        }
    result = {
        "schema": "tvsim.qwen35_dtree_1rw.v1",
        "sources": {"p44_1r1w_events": str(P44.relative_to(ROOT)), "p45_1r1w_physical": str(P45.relative_to(ROOT))},
        "scope": {
            "timing": "32 event configurations rebuilt with 1RW local banks and the ASAP7-verified 7-cycle II=1 D-tree",
            "physical": "the same 64-KiB 1024-bit 1RW bank now drives both local port timing and SRAM area/leakage",
            "energy": "dynamic action energy is unchanged from P44/P45; SRAM and D-tree static leakage are integrated over the new 1RW cycles",
            "area": "unchanged from P45 because bank capacity and compute configuration are unchanged",
            "time_unit": "cycles; seconds explicitly at 500 MHz and single-step proxy only",
        },
        "results": rows,
        "summary": summary,
        "limitations": [
            "The scheduler uses operation-level read-plus-write serialization for 1RW banks, not cycle-accurate SRAM arbitration",
            "Shared activation capacity and 256-B/cycle transport remain a proxy; per-bank producer-write scheduling and NoC topology remain open",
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
