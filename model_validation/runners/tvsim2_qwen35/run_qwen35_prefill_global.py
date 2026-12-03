"""P38: full 32-layer Qwen3.5 Prefill with global weight delivery and FFN DSE."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import (
    WEIGHT_KINDS,
    schedule_global_gdn,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import (
    BODY_LAYERS,
    build_qwen35_prefill_graph,
    prefill_physical_capacity_kib,
)
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_global/"
    "qwen35_prefill_global_v1.json"
)
CASE_DIR = OUTPUT.parent / "cases"
KIB = 1024


def traffic_contract(ops: list[dict[str, Any]]) -> dict[str, int]:
    by_kind: dict[str, int] = {}
    for op in ops:
        by_kind[op["kind"]] = by_kind.get(op["kind"], 0) + op.get("external_transfer_kib", 0)
    return {
        "body_weight_kib": sum(by_kind.get(kind, 0) for kind in WEIGHT_KINDS),
        "lm_head_weight_kib": by_kind.get("lm_head", 0),
        "activation_read_kib": by_kind.get("x_load", 0) + by_kind.get("lm_head_gather", 0),
        "checkpoint_write_kib": by_kind.get("x_store", 0),
        "kv_write_kib": by_kind.get("kv_store", 0),
        "gdn_state_write_kib": by_kind.get("gdn_state_store", 0),
        "noc_leaf_per_core_kib": sum(by_kind.values()),
    }


def main() -> None:
    graphs: dict[tuple[str, int], list[dict[str, Any]]] = {}
    configs = [
        {"name": "single_full_h_64GBps", "cores": 1, "delivery": "broadcast", "dram": 128, "ffn": "full_h", "groups": 1},
        {"name": "8p_full_h_broadcast_64GBps", "cores": 8, "delivery": "broadcast", "dram": 128, "ffn": "full_h", "groups": 1},
        {"name": "8p_full_h_unicast_64GBps", "cores": 8, "delivery": "unicast", "dram": 128, "ffn": "full_h", "groups": 1},
        {"name": "8p_full_h_broadcast_128GBps", "cores": 8, "delivery": "broadcast", "dram": 256, "ffn": "full_h", "groups": 1},
        {"name": "8p_full_h_broadcast_64GBps_2group", "cores": 8, "delivery": "broadcast", "dram": 128, "ffn": "full_h", "groups": 2},
        {"name": "single_stream_downacc_64GBps", "cores": 1, "delivery": "broadcast", "dram": 128, "ffn": "stream_downacc", "groups": 1},
        {"name": "8p_stream_downacc_broadcast_64GBps", "cores": 8, "delivery": "broadcast", "dram": 128, "ffn": "stream_downacc", "groups": 1},
    ]
    only = os.environ.get("QWEN35_PREFILL_ONLY")
    if only:
        configs = [config for config in configs if config["name"] == only]
        if not configs:
            raise ValueError(f"unknown Prefill configuration {only}")
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for config in configs:
        case_path = CASE_DIR / f"{config['name']}.json"
        if case_path.exists():
            row = json.loads(case_path.read_text())
            rows.append(row)
            print(f"loaded {case_path}", flush=True)
            if only:
                return
            continue
        key = (config["ffn"], config["groups"])
        if key not in graphs:
            graphs[key] = build_qwen35_prefill_graph(
                vector_lanes=256,
                group_buffers=config["groups"],
                ffn_mode=config["ffn"],
            )
        graph = graphs[key]
        result = schedule_global_gdn(
            graph,
            core_count=config["cores"],
            delivery=config["delivery"],
            dram_bytes_per_cycle=config["dram"],
            leaf_fifo_kib=32,
            port_model="1r1w",
            dram_arbitration="round_robin",
        )
        contract = traffic_contract(graph)
        row = {
            "configuration": config["name"],
            "body_layers": BODY_LAYERS,
            "ffn_mode": config["ffn"],
            "input_group_buffers": config["groups"],
            "physical_capacity": prefill_physical_capacity_kib(config["groups"], config["ffn"]),
            **result,
            "modeled_first_token_cycles": result["makespan_cycles_per_gdn_layer"],
            "modeled_first_token_time_s": result["makespan_cycles_per_gdn_layer"] / FREQUENCY_HZ,
            "traffic_contract_per_core": contract,
            "completion_spread_cycles": max(core["completion_cycle"] for core in result["per_core"])
            - min(core["completion_cycle"] for core in result["per_core"]),
        }
        expected_body = contract["body_weight_kib"] * KIB
        expected_lm = contract["lm_head_weight_kib"] * KIB * config["cores"]
        expected_weight = (
            expected_body + expected_lm
            if config["delivery"] == "broadcast"
            else expected_body * config["cores"] + expected_lm
        )
        row["traffic_audit"] = {
            "expected_dram_weight_bytes": expected_weight,
            "expected_activation_read_bytes": contract["activation_read_kib"] * KIB * config["cores"],
            "expected_write_bytes": (
                contract["checkpoint_write_kib"]
                + contract["kv_write_kib"]
                + contract["gdn_state_write_kib"]
            ) * KIB * config["cores"],
            "expected_noc_leaf_bytes": contract["noc_leaf_per_core_kib"] * KIB * config["cores"],
        }
        assert result["dram_weight_bytes"] == expected_weight
        assert result["dram_x_bytes"] == row["traffic_audit"]["expected_activation_read_bytes"]
        assert result["dram_write_bytes"] == row["traffic_audit"]["expected_write_bytes"]
        assert result["noc_leaf_bytes"] == row["traffic_audit"]["expected_noc_leaf_bytes"]
        case_path.write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        print(
            f"{config['name']:43s} cycles={row['modeled_first_token_cycles']:11d} "
            f"time={row['modeled_first_token_time_s']:.6f}s ops={row['operation_count']}",
            flush=True,
        )
        if only:
            return

    by_name = {row["configuration"]: row for row in rows}
    unicast = by_name["8p_full_h_unicast_64GBps"]
    broadcast = by_name["8p_full_h_broadcast_64GBps"]
    stream = by_name["8p_stream_downacc_broadcast_64GBps"]
    result = {
        "schema": "tvsim.qwen35_prefill_global.v1",
        "scope": {
            "model": "Qwen3.5-9B text backbone: 24 GDN + 8 Full-GQA layers, one FFN per layer, final-position LM Head",
            "workload": "B equals active core count; primary 8P/B8, Lin=1024, 128-token macroblocks",
            "gdn": "P35 fine-grained recurrence/projection graph replicated across 24 layers",
            "gqa_ffn": "explicit head/tile macro events with local port service; not production-kernel or RTL validation",
            "checkpoints": "one 512-KiB X load and store per macroblock; 2-MiB-plus-conv GDN state handoff and 256-KiB GQA KV writes",
            "ffn_full_h_capacity": "persistent attention state/KV 2048 KiB + FFN full-H live set 2240 KiB = 4288 KiB = 67 banks",
            "ffn_stream_capacity": "persistent state/KV 2048 KiB + streamed Downacc live set 1744 KiB = 3792 KiB, within 4 MiB",
            "lm_head": "N-axis partitioned, not broadcast; logical 1940 tiles padded to 1944 physical tiles = 243 per core, M=8",
            "memory": "shared round-robin DRAM, per-core 256-B/cycle NoC/DMA and 32-KiB dual-slot leaf FIFO",
            "time_unit": "cycles; seconds are explicitly at 500 MHz and remain modeled first-token proxies, not validated TTFT",
        },
        "results": rows,
        "summary": {
            "configurations": len(rows),
            "single_full_h_cycles": by_name["single_full_h_64GBps"]["modeled_first_token_cycles"],
            "broadcast_full_h_cycles": broadcast["modeled_first_token_cycles"],
            "unicast_full_h_cycles": unicast["modeled_first_token_cycles"],
            "full_h_global_broadcast_speedup": unicast["modeled_first_token_cycles"] / broadcast["modeled_first_token_cycles"],
            "stream_downacc_cycles": stream["modeled_first_token_cycles"],
            "full_h_vs_stream_downacc_reduction_percent": 100 * (1 - broadcast["modeled_first_token_cycles"] / stream["modeled_first_token_cycles"]),
            "dual_group_cycles": by_name["8p_full_h_broadcast_64GBps_2group"]["modeled_first_token_cycles"],
            "broadcast_128GBps_cycles": by_name["8p_full_h_broadcast_128GBps"]["modeled_first_token_cycles"],
        },
        "limitations": [
            "GQA/FFN and LM Head are macro-operation models, while GDN recurrence is finer-grained; this is not uniform RTL-level accuracy",
            "Final RMSNorm, sampling algorithms and production GDN conv/control/numerical kernels are not fully validated",
            "NoC multicast topology, per-link contention, command-level DRAM, refresh and read/write turnaround remain abstract",
            "Full-H uses 67 physical banks and cannot be reported as a 4-MiB configuration; streamed Downacc retains high local accumulator traffic",
            "The LM Head pads four physical N tiles across 8P; logical and padded vocabulary work are reported separately",
            "Results do not include Decode, TPOT, mixed service, complete energy, area, thermal or final architecture DSE",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
