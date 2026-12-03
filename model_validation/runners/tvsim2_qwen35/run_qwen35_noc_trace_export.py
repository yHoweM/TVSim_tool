"""P72: export timed D12 NoC flows from the operation-level event scheduler.

The JSONL contains real start/end cycles and P71 source/destination endpoints.
It is a TVSim event trace ready for a future BookSim2 injection adapter, not a
BookSim2 result. DRAM byte addresses remain a separate Ramulator2 concern.
"""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import add_shared_activation_stores
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P71 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_flow_contract/qwen35_noc_flow_contract_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p72_Qwen35_D12真实时序NoC流量导出_20261202.md"
WORK = OUTPUT.parent / "artifacts"
EVENT_PATH = WORK / "d12_event_with_trace.json"
FLOW_PATH = WORK / "d12_noc_flows.jsonl"
P_CORES = 4
D_CORES = 12
SHARED_NODE = 16
MC_NODE = 17
FLIT_BYTES = 256
HISTORY = 1024


def _graph() -> list[dict[str, Any]]:
    graph = build_dtree_partition_graph(
        batch=8,
        history_tokens=HISTORY,
        trees_per_core=16,
        core_count=D_CORES,
        activation_model="explicit",
    )
    return add_shared_activation_stores(graph, 8)


def _event(graph: list[dict[str, Any]]) -> dict[str, Any]:
    if EVENT_PATH.is_file():
        return json.loads(EVENT_PATH.read_text(encoding="utf-8"))
    event = schedule_dtree_partition(
        graph,
        core_count=D_CORES,
        dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256,
        leaf_fifo_kib=32,
        port_model="1rw",
        collect_trace=True,
    )
    _write(EVENT_PATH, event)
    return event


def _flow(op: dict[str, Any], start: dict[str, Any], finish: dict[str, Any]) -> dict[str, Any]:
    core = P_CORES + op["core"]
    if start["external_bytes"]:
        is_write = op.get("external_direction", "read") == "write"
        kind = "dram_write" if is_write else "dram_read"
        source, destination = (core, MC_NODE) if is_write else (MC_NODE, core)
        size = start["external_bytes"]
    elif start["activation_bytes"]:
        is_write = op.get("activation_direction", "read") == "write"
        kind = "shared_activation_write" if is_write else "shared_activation_read"
        source, destination = (core, SHARED_NODE) if is_write else (SHARED_NODE, core)
        size = start["activation_bytes"]
    else:
        raise ValueError("operation has no network bytes")
    return {
        "op_id": op["id"],
        "op_name": op["name"],
        "flow_type": kind,
        "source": source,
        "destination": destination,
        "bytes": size,
        "packet_count_256B": ceil(size / FLIT_BYTES),
        "start_cycle": start["cycle"],
        "finish_cycle": finish["cycle"],
        "leaf_occupancy_cycles": start["leaf_occupancy_cycles"],
        "service_cycles": start["service_cycles"],
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    graph = _graph()
    event = _event(graph)
    trace = event["trace_events"]
    starts = [row for row in trace if row["event"] == "start"]
    finishes = {row["op_id"]: row for row in trace if row["event"] == "finish"}
    assert len(starts) == len(finishes) == len(graph)
    flows = []
    for start in starts:
        if not (start["external_bytes"] or start["activation_bytes"]):
            continue
        op = graph[start["op_id"]]
        flow = _flow(op, start, finishes[op["id"]])
        flow["flow_id"] = f"f{len(flows):08d}"
        flows.append(flow)
    with FLOW_PATH.open("w", encoding="utf-8") as handle:
        for flow in flows:
            handle.write(json.dumps(flow, separators=(",", ":")) + "\n")

    assert sum(row["bytes"] for row in flows) == event["noc_leaf_bytes"]
    assert all(row["finish_cycle"] >= row["start_cycle"] for row in flows)
    assert all(row["source"] in range(18) and row["destination"] in range(18) for row in flows)
    by_type: dict[str, dict[str, int]] = {}
    for flow in flows:
        row = by_type.setdefault(flow["flow_type"], {"flows": 0, "bytes": 0, "packets": 0})
        row["flows"] += 1
        row["bytes"] += flow["bytes"]
        row["packets"] += flow["packet_count_256B"]
    document = {
        "schema": "tvsim.qwen35_noc_trace_export.v1",
        "scope": {
            "candidate": "P4/SA1/D12/T16, B8, h=1024, baseline NoC latency",
            "endpoints": {"P": [0, 1, 2, 3], "D": list(range(4, 16)), "shared_activation": 16, "dram_mc": 17},
            "timing": "actual scheduler dispatch start and completion finish cycles; no synthetic uniform injection",
            "packetization": "one 256-byte flit per BookSim2 packet; Ramulator2 uses separate 32-byte DRAM transactions",
            "status": "TVSim flow export only; not yet injected into BookSim2",
        },
        "input_sha256": {"P71": hashlib.sha256(P71.read_bytes()).hexdigest()},
        "event_makespan_cycles": event["makespan_cycles_per_gdn_layer"],
        "event_noc_leaf_bytes": event["noc_leaf_bytes"],
        "operation_count": len(graph),
        "start_finish_event_count": len(trace),
        "flow_count": len(flows),
        "total_packets_256B": sum(row["packet_count_256B"] for row in flows),
        "by_type": by_type,
        "flow_file": str(FLOW_PATH.relative_to(ROOT)),
        "flow_sha256": hashlib.sha256(FLOW_PATH.read_bytes()).hexdigest(),
        "first_flows": flows[:8],
        "last_flows": flows[-4:],
        "limitations": [
            "This is a real TVSim operation-level trace, not beat-level NoC simulation",
            "The shared-MC and shared-store endpoints follow P71; physical channel counts and floorplan remain open",
            "No BookSim2 latency, Ramulator2 latency, full-service, power or thermal result is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P72 — Qwen3.5-9B D12真实时序NoC流量导出", "",
        "日期：2026-12-02  ", "状态：从D12 h=1024真实调度事件导出带start/finish、source/destination和bytes的JSONL流量。", "",
        "## 1. 契约", "",
        "- P4节点为0–3，D12节点为4–15，shared activation为16，DRAM MC为17，与P71一致。",
        "- 每条流记录真实dispatch start、completion finish、操作名、流类型、字节数和256-B flit数。",
        "- 这是调度器真实时序，不是uniform/transpose合成注入；Ramulator的32-B DRAM事务粒度另行处理。", "",
        "## 2. 导出结果", "",
        f"- 操作数：**{len(graph):,}**；start/finish事件：**{len(trace):,}**；网络流：**{len(flows):,}**。",
        f"- 总NoC bytes：**{event['noc_leaf_bytes']:,}**；256-B packets：**{document['total_packets_256B']:,}**。",
        f"- makespan：**{event['makespan_cycles_per_gdn_layer']:,} cycles**。",
        f"- JSONL SHA-256：`{document['flow_sha256']}`。", "",
        "| 流类型 | 流数 | bytes | 256-B packets |",
        "|---|---:|---:|---:|",
    ]
    for kind, row in by_type.items():
        lines.append(f"| {kind} | {row['flows']} | {row['bytes']} | {row['packets']} |")
    lines += [
        "", "所有流的source/destination均位于0–17，finish不早于start，流量总和与调度器NoC leaf bytes完全一致。", "",
        "## 3. 证据与下一步", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        f"- 流量：`{FLOW_PATH.relative_to(ROOT)}`",
        f"- 原始事件：`{EVENT_PATH.relative_to(ROOT)}`",
        "- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_noc_trace_export.py`", "",
        "下一步需要BookSim2的显式trace injection适配器，按flow的start/source/destination/packet_count注入，而不是把流量重新拟合成uniform。当前尚未执行该注入。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "flows": len(flows), "bytes": event["noc_leaf_bytes"],
        "packets": document["total_packets_256B"], "by_type": by_type,
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
