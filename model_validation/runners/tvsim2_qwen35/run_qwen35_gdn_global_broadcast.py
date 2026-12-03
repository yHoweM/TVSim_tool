"""P37: global multi-core DRAM/NoC/DMA broadcast and backpressure replay."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.gdn_input_path import build_gdn_input_projection_graph

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_global_broadcast/"
    "qwen35_gdn_global_broadcast_v1.json"
)
LANES = 256
MIB = 1024 * 1024


def main() -> None:
    graphs = {
        groups: build_gdn_input_projection_graph(LANES, group_buffers=groups)
        for groups in (1, 2)
    }
    single_core = []
    for groups in (1, 2):
        result = schedule_global_gdn(
            graphs[groups],
            core_count=1,
            delivery="broadcast",
            dram_bytes_per_cycle=128,
        )
        single_core.append(
            {
                "configuration": f"single_core_{groups}group",
                "input_group_buffers": groups,
                **result,
            }
        )

    configs = [
        # Equal global 64-GB/s DRAM budget and full 8P fanout.
        {"name": "8p_unicast_64GBps_fifo32", "cores": 8, "delivery": "unicast", "dram": 128, "fifo": 32, "groups": 1},
        {"name": "8p_broadcast_32GBps_fifo32", "cores": 8, "delivery": "broadcast", "dram": 64, "fifo": 32, "groups": 1},
        {"name": "8p_broadcast_64GBps_fifo16", "cores": 8, "delivery": "broadcast", "dram": 128, "fifo": 16, "groups": 1},
        {"name": "8p_broadcast_64GBps_fifo32", "cores": 8, "delivery": "broadcast", "dram": 128, "fifo": 32, "groups": 1},
        {"name": "8p_broadcast_64GBps_fifo64", "cores": 8, "delivery": "broadcast", "dram": 128, "fifo": 64, "groups": 1},
        {"name": "8p_broadcast_128GBps_fifo32", "cores": 8, "delivery": "broadcast", "dram": 256, "fifo": 32, "groups": 1},
        {"name": "8p_broadcast_64GBps_2group", "cores": 8, "delivery": "broadcast", "dram": 128, "fifo": 32, "groups": 2},
        # Active-core/fanout scaling for B=1/2/4/8.
        {"name": "2p_broadcast_64GBps_fifo32", "cores": 2, "delivery": "broadcast", "dram": 128, "fifo": 32, "groups": 1},
        {"name": "4p_broadcast_64GBps_fifo32", "cores": 4, "delivery": "broadcast", "dram": 128, "fifo": 32, "groups": 1},
    ]
    rows: list[dict[str, Any]] = []
    matched_single: dict[tuple[int, int, int], dict[str, Any]] = {}
    for config in configs:
        result = schedule_global_gdn(
            graphs[config["groups"]],
            core_count=config["cores"],
            delivery=config["delivery"],
            dram_bytes_per_cycle=config["dram"],
            leaf_fifo_kib=config["fifo"],
            port_model="1r1w",
        )
        key = (config["groups"], config["dram"], config["fifo"])
        if key not in matched_single:
            matched_single[key] = schedule_global_gdn(
                graphs[config["groups"]],
                core_count=1,
                delivery="broadcast",
                dram_bytes_per_cycle=config["dram"],
                leaf_fifo_kib=config["fifo"],
                port_model="1r1w",
            )
        reference = matched_single[key]
        rows.append(
            {
                "configuration": config["name"],
                "fp32_vector_lanes_per_cycle": LANES,
                "input_group_buffers": config["groups"],
                **result,
                "matched_single_core_cycles": reference["makespan_cycles_per_gdn_layer"],
                "global_overhead_vs_matched_single_cycles": (
                    result["makespan_cycles_per_gdn_layer"]
                    - reference["makespan_cycles_per_gdn_layer"]
                ),
                "global_overhead_vs_matched_single_percent": 100 * (
                    result["makespan_cycles_per_gdn_layer"]
                    / reference["makespan_cycles_per_gdn_layer"]
                    - 1
                ),
            }
        )

    by_name = {row["configuration"]: row for row in rows}
    unicast = by_name["8p_unicast_64GBps_fifo32"]
    baseline = by_name["8p_broadcast_64GBps_fifo32"]
    for row in rows:
        if row["core_count"] == 8:
            row["speedup_vs_8p_unicast_64GBps"] = (
                unicast["makespan_cycles_per_gdn_layer"]
                / row["makespan_cycles_per_gdn_layer"]
            )
        row["dram_total_mib"] = row["dram_total_bytes"] / MIB
        row["noc_leaf_mib"] = row["noc_leaf_bytes"] / MIB

    result = {
        "schema": "tvsim.qwen35_gdn_global_broadcast.v1",
        "scope": {
            "global_timeline": True,
            "model": "one GDN layer, 1024 tokens per core, eight 128-token macroblocks, 256 FP32 vector lanes",
            "core_scaling": "1/2/4/8 active P cores correspond to the current B=1/2/4/8 one-batch-per-core mapping",
            "dram": "one shared work-conserving resource with round-robin arbitration; broadcast reads a weight once, unicast reads it per core; X is always private",
            "noc_dma": "independent 256-B/cycle NoC leaf and DMA stream per core; every core receives every broadcast weight",
            "local_compute_sram": "independent SA/vector/DMA engines, job/QK/state/X/Yg banks and ports per core",
            "broadcast_issue": "same oldest-ready weight operation must be ready on all active cores; later private work can proceed when synchronization blocks",
            "fifo": "16-KiB slots; one slot alternates produce/consume, two or more overlap; 512-KiB weights stream through rather than being wholly buffered",
            "port_occupancy": "all local and external resources are held for full macro-operation service",
            "baseline_configuration": "8p_broadcast_64GBps_fifo32",
            "p36_ideal_single_core_cycles": single_core[0]["makespan_cycles_per_gdn_layer"],
        },
        "single_core_regression": single_core,
        "results": rows,
        "summary": {
            "global_replays": len(rows),
            "unicast_64GBps_cycles": unicast["makespan_cycles_per_gdn_layer"],
            "broadcast_64GBps_cycles": baseline["makespan_cycles_per_gdn_layer"],
            "global_broadcast_speedup": unicast["makespan_cycles_per_gdn_layer"] / baseline["makespan_cycles_per_gdn_layer"],
            "p36_ideal_speedup": 36020096 / 6593904,
            "broadcast_64GBps_dram_mib": baseline["dram_total_mib"],
            "unicast_64GBps_dram_mib": unicast["dram_total_mib"],
            "broadcast_64GBps_noc_leaf_mib": baseline["noc_leaf_mib"],
            "fifo16_cycles": by_name["8p_broadcast_64GBps_fifo16"]["makespan_cycles_per_gdn_layer"],
            "fifo64_cycles": by_name["8p_broadcast_64GBps_fifo64"]["makespan_cycles_per_gdn_layer"],
            "dual_group_cycles": by_name["8p_broadcast_64GBps_2group"]["makespan_cycles_per_gdn_layer"],
        },
        "limitations": [
            "Global arbitration and finite-FIFO service are operation-level conservative models, not beat-level NoC or command-level DRAM",
            "Broadcast uses synchronized identical shapes and does not yet model multicast tree topology or per-link route contention",
            "DRAM refresh, bank conflicts, read/write turnaround and channel-level arbitration are abstracted by aggregate sustainable bandwidth",
            "Only non-resident P35 weights are modeled; cache hits, GQA/FFN, Decode and mixed services remain open",
            "FIFO throttle cycles are transfer-service components, not additive stall cycles or standalone makespan contributions",
            "Results are not final TTFT, energy, area, thermal or frozen architecture conclusions",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for row in single_core:
        print(f"{row['configuration']:34s} layer={row['makespan_cycles_per_gdn_layer']:9d}")
    for row in rows:
        print(
            f"{row['configuration']:34s} layer={row['makespan_cycles_per_gdn_layer']:9d} "
            f"DRAM={row['dram_total_mib']:7.1f} MiB NoC={row['noc_leaf_mib']:7.1f} MiB "
            f"speedup={row.get('speedup_vs_8p_unicast_64GBps', 0):5.3f} "
            f"FIFOthr={row['fifo_throttle_cycles']:8d}"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
