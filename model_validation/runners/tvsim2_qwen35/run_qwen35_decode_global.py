"""P40: first cached-Decode token with global P-only weight delivery."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    BODY_LAYERS,
    GDN_STATE_TRANSFER_KIB,
    KV_APPEND_KIB,
    SA_MACS_PER_CYCLE,
    build_qwen35_decode_graph,
    decode_macs_per_core,
    independent_decode_macs_per_core,
)
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_decode_global/"
    "qwen35_decode_global_v1.json"
)
CASE_DIR = OUTPUT.parent / "cases"
KIB = 1024
MIB = KIB * KIB
BATCH = 8
HISTORY_TOKENS = 1024


def traffic_contract(ops: list[dict[str, Any]]) -> dict[str, int]:
    by_kind: dict[str, int] = {}
    for op in ops:
        by_kind[op["kind"]] = by_kind.get(op["kind"], 0) + op.get("external_transfer_kib", 0)
    return {
        "body_weight_kib": by_kind.get("decode_linear", 0),
        "lm_head_weight_kib": by_kind.get("lm_head", 0),
        "activation_read_kib": by_kind.get("x_load", 0) + by_kind.get("lm_head_gather", 0),
        "gdn_state_read_kib": by_kind.get("gdn_state_read", 0),
        "gqa_kv_read_kib": by_kind.get("kv_read", 0),
        "checkpoint_write_kib": by_kind.get("x_store", 0),
        "gqa_kv_append_kib": by_kind.get("kv_store", 0),
        "gdn_state_write_kib": by_kind.get("gdn_state_store", 0),
        "noc_leaf_per_core_kib": sum(by_kind.values()),
    }


def _audit_macs(ops: list[dict[str, Any]], batch: int, history_tokens: int) -> dict[str, int]:
    graph = decode_macs_per_core(ops)
    independent = independent_decode_macs_per_core(batch, history_tokens)
    for key in ("body", "lm_head_padded", "total_padded"):
        assert graph[key] == independent[key], (key, graph[key], independent[key])
    assert graph["gdn_linear"] == BODY_LAYERS // 4 * 3 * independent["gdn_linear_per_layer"]
    assert graph["gdn_recurrent"] == BODY_LAYERS // 4 * 3 * independent["gdn_recurrent_per_layer"]
    assert graph["gqa_linear"] == BODY_LAYERS // 4 * independent["gqa_linear_per_layer"]
    assert graph["gqa_attention"] == BODY_LAYERS // 4 * independent["gqa_attention_per_layer"]
    return {**graph, "independent_closed_form": independent}


def main() -> None:
    configs = [
        {"name": "single_broadcast_64GBps", "cores": 1, "delivery": "broadcast", "dram": 128, "fifo": 32},
        {"name": "8p_broadcast_64GBps", "cores": 8, "delivery": "broadcast", "dram": 128, "fifo": 32},
        {"name": "8p_unicast_64GBps", "cores": 8, "delivery": "unicast", "dram": 128, "fifo": 32},
        {"name": "8p_broadcast_128GBps", "cores": 8, "delivery": "broadcast", "dram": 256, "fifo": 32},
        {"name": "8p_broadcast_64GBps_fifo16", "cores": 8, "delivery": "broadcast", "dram": 128, "fifo": 16},
    ]
    only = os.environ.get("QWEN35_DECODE_ONLY")
    if only:
        configs = [config for config in configs if config["name"] == only]
        if not configs:
            raise ValueError(f"unknown Decode configuration {only}")
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    graphs: dict[int, list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    for config in configs:
        case_path = CASE_DIR / f"{config['name']}.json"
        if case_path.exists() and not os.environ.get("QWEN35_DECODE_REBUILD"):
            row = json.loads(case_path.read_text())
            row["aggregate_dram_gbps"] = row["dram_bytes_per_cycle"] / 2
            case_path.write_text(json.dumps(row, indent=2) + "\n")
            rows.append(row)
            print(f"loaded {case_path}", flush=True)
            if only:
                return
            continue
        cores = config["cores"]
        if cores not in graphs:
            graphs[cores] = build_qwen35_decode_graph(batch=cores, history_tokens=HISTORY_TOKENS)
        graph = graphs[cores]
        contract = traffic_contract(graph)
        macs = _audit_macs(graph, cores, HISTORY_TOKENS)
        result = schedule_global_gdn(
            graph,
            core_count=config["cores"],
            delivery=config["delivery"],
            dram_bytes_per_cycle=config["dram"],
            leaf_fifo_kib=config["fifo"],
            port_model="1r1w",
            dram_arbitration="round_robin",
        )
        cores = config["cores"]
        cycles = result["makespan_cycles_per_gdn_layer"]
        expected_body = contract["body_weight_kib"] * KIB
        expected_lm = contract["lm_head_weight_kib"] * KIB * cores
        expected_weight = expected_body + expected_lm if config["delivery"] == "broadcast" else expected_body * cores + expected_lm
        expected_write = (
            contract["checkpoint_write_kib"]
            + contract["gqa_kv_append_kib"]
            + contract["gdn_state_write_kib"]
        ) * KIB * cores
        audit = {
            "expected_dram_weight_bytes": expected_weight,
            "expected_activation_read_bytes": contract["activation_read_kib"] * KIB * cores,
            "expected_gdn_state_read_bytes": contract["gdn_state_read_kib"] * KIB * cores,
            "expected_gqa_kv_read_bytes": contract["gqa_kv_read_kib"] * KIB * cores,
            "expected_write_bytes": expected_write,
            "expected_noc_leaf_bytes": contract["noc_leaf_per_core_kib"] * KIB * cores,
        }
        assert result["dram_weight_bytes"] == audit["expected_dram_weight_bytes"]
        assert result["dram_x_bytes"] == audit["expected_activation_read_bytes"]
        assert result["dram_state_read_bytes"] == audit["expected_gdn_state_read_bytes"]
        assert result["dram_kv_read_bytes"] == audit["expected_gqa_kv_read_bytes"]
        assert result["dram_write_bytes"] == audit["expected_write_bytes"]
        assert result["noc_leaf_bytes"] == audit["expected_noc_leaf_bytes"]
        sa_busy = max(core["sa_busy_cycles"] for core in result["per_core"])
        time_s = cycles / FREQUENCY_HZ
        row = {
            "configuration": config["name"],
            "body_layers": BODY_LAYERS,
            "batch": cores,
            "history_tokens": HISTORY_TOKENS,
            "attention_context_tokens": HISTORY_TOKENS + 1,
            **result,
            "modeled_decode_step_cycles": cycles,
            "modeled_decode_step_time_s": time_s,
            "modeled_tpot_proxy_s": time_s,
            "modeled_tokens_per_second_per_batch": 1 / time_s,
            "modeled_aggregate_tokens_per_second": cores / time_s,
            "traffic_contract_per_core": contract,
            "traffic_audit": audit,
            "mac_audit_per_core": macs,
            "sa_utilization": {
                "body_m1_macs_over_end_to_end_array_capacity": macs["body"] / (cycles * SA_MACS_PER_CYCLE),
                "all_macs_over_busy_sa_capacity": macs["total_padded"] / (sa_busy * SA_MACS_PER_CYCLE),
                "all_macs_over_end_to_end_array_capacity": macs["total_padded"] / (cycles * SA_MACS_PER_CYCLE),
                "note": "Body projection/recurrence/attention M=1 except the 128x128 outer update; LM Head uses M=batch after gather",
            },
            "completion_spread_cycles": max(core["completion_cycle"] for core in result["per_core"])
            - min(core["completion_cycle"] for core in result["per_core"]),
        }
        case_path.write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        print(
            f"{config['name']:38s} cycles={cycles:11d} time={time_s:.6f}s "
            f"DRAM={result['dram_total_bytes'] / MIB:10.2f} MiB ops={result['operation_count']}",
            flush=True,
        )
        if only:
            return

    by_name = {row["configuration"]: row for row in rows}
    single = by_name["single_broadcast_64GBps"]
    broadcast = by_name["8p_broadcast_64GBps"]
    unicast = by_name["8p_unicast_64GBps"]
    fast = by_name["8p_broadcast_128GBps"]
    fifo16 = by_name["8p_broadcast_64GBps_fifo16"]
    result = {
        "schema": "tvsim.qwen35_decode_global.v1",
        "scope": {
            "model": "Qwen3.5-9B: 24 GDN + 8 Full-GQA layers, one FFN per layer, final LM Head",
            "workload": "first cached Decode step after B=8, Lin=1024 Prefill; current token attends 1024 history tokens plus itself",
            "mapping": "P-only, one batch per active core, one 128x128 SA per core; body M=1 GEMV; LM Head gathers B batches and N-partitions vocabulary",
            "gdn": "2072 KiB state+conv read and write per layer/core; per head decay, K^T S, delta, outer-product update and Q^T S",
            "gqa": "128-token historical KV tiles, two buffers per KV group, four Q heads per loaded tile; 2 KiB current K/V append per layer/core",
            "ffn": "full-H Decode dataflow; H is 12 KiB per batch, with continuous K=12288 Down calls",
            "memory": "shared round-robin DRAM, per-core 256-B/cycle NoC/DMA, 1R1W local ports and 32-KiB dual-slot weight FIFO unless stated",
            "time_unit": "cycles; seconds are explicitly at 500 MHz and are Decode-step/TPOT proxies, not validated production TPOT",
        },
        "results": rows,
        "summary": {
            "configurations": len(rows),
            "single_cycles": single["modeled_decode_step_cycles"],
            "broadcast_cycles": broadcast["modeled_decode_step_cycles"],
            "unicast_cycles": unicast["modeled_decode_step_cycles"],
            "broadcast_speedup_vs_unicast": unicast["modeled_decode_step_cycles"] / broadcast["modeled_decode_step_cycles"],
            "broadcast_dram_reduction_vs_unicast_percent": 100 * (1 - broadcast["dram_total_bytes"] / unicast["dram_total_bytes"]),
            "broadcast_dram_mib": broadcast["dram_total_bytes"] / MIB,
            "unicast_dram_mib": unicast["dram_total_bytes"] / MIB,
            "broadcast_noc_leaf_mib": broadcast["noc_leaf_bytes"] / MIB,
            "broadcast_128GBps_cycles": fast["modeled_decode_step_cycles"],
            "bandwidth_doubling_cycle_reduction_percent": 100 * (1 - fast["modeled_decode_step_cycles"] / broadcast["modeled_decode_step_cycles"]),
            "fifo16_cycles": fifo16["modeled_decode_step_cycles"],
            "fifo16_slowdown_vs_fifo32": fifo16["modeled_decode_step_cycles"] / broadcast["modeled_decode_step_cycles"],
            "broadcast_body_m1_end_to_end_sa_utilization": broadcast["sa_utilization"]["body_m1_macs_over_end_to_end_array_capacity"],
            "broadcast_all_mac_busy_sa_utilization": broadcast["sa_utilization"]["all_macs_over_busy_sa_capacity"],
            "broadcast_tpot_proxy_s": broadcast["modeled_tpot_proxy_s"],
            "broadcast_aggregate_tokens_per_second": broadcast["modeled_aggregate_tokens_per_second"],
        },
        "limitations": [
            "This is one cached Decode step, not a full Lout sweep or a validated end-to-end serving result",
            "P-only M=1 SA mapping is a baseline, not a claim that large systolic arrays are efficient GEMV engines",
            "GDN state arithmetic and FP8/FP32 mixed-precision numerics are modeled, not validated against production kernels",
            "Online softmax, conv/control and local SRAM port schedules are explicit proxies rather than RTL implementations",
            "NoC multicast topology, per-link contention, command-level DRAM, refresh and read/write turnaround remain abstract",
            "LM Head local consume is modeled; global vocabulary reduction, sampling and token-ID writeback are not closed",
            "Decode energy, D-core mapping, P/D utilization, mixed service and final TPOT/EDP remain subsequent work",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
