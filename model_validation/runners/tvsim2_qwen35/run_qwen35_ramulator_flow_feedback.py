"""P75: byte-addressed Ramulator2 flow smoke and per-operation TVSim feedback.

Five independent x16 LPDDR5-6400 channels match the event model's 64 GB/s peak.
One whole read flow and one whole write flow are fragmented into 32-byte
requests. The deterministic packed address layout is subset-private, not a final
physical tensor map. Real completion delays feed back through the D12 scheduler.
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
from tvsim_core.memory.ramulator import RamulatorMemory, create_public_lpddr5_simulation

ROOT = Path(__file__).resolve().parents[3]
P72 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_ramulator_flow_feedback/qwen35_ramulator_flow_feedback_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p75_Qwen35_Ramulator逐操作地址请求与TVSim回灌_20261202.md"
WORK = OUTPUT.parent / "artifacts"
BASELINE_EVENT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/artifacts/d12_event_with_trace.json"
CHANNELS = 5
TX_BYTES = 32
GLOBAL_CYCLE_PS = 2000
MEMORY_CYCLE_PS = 1250
TX_PER_GLOBAL_CYCLE = 4


def select_flows(flows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    read = next(flow for flow in flows if flow["flow_type"] == "dram_read")
    write = min(
        (flow for flow in flows if flow["flow_type"] == "dram_write"),
        key=lambda flow: (flow["bytes"], flow["start_cycle"]),
    )
    return [read, write]


def build_request_trace(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    requests = []
    base = 0
    for flow in selected:
        if flow["bytes"] % TX_BYTES:
            raise ValueError("P75 smoke requires whole 32-byte transactions")
        count = flow["bytes"] // TX_BYTES
        for index in range(count):
            address = base + index * TX_BYTES
            requests.append({
                "request_id": f"{flow['flow_id']}:r{index}",
                "flow_id": flow["flow_id"],
                "op_id": flow["op_id"],
                "op_name": flow["op_name"],
                "flow_type": flow["flow_type"],
                "address": address,
                "size_bytes": TX_BYTES,
                "is_write": flow["flow_type"] == "dram_write",
                "issue_cycle": flow["start_cycle"] + index // TX_PER_GLOBAL_CYCLE,
                "channel": (address // TX_BYTES) % CHANNELS,
            })
        base += flow["bytes"]
    requests.sort(key=lambda row: (row["issue_cycle"], row["request_id"]))
    return requests


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def run_ramulator(requests: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    states = []
    for channel in range(CHANNELS):
        simulation = create_public_lpddr5_simulation(channel_width_bits=16)
        assert simulation.transaction_bytes == TX_BYTES
        states.append({"channel": channel, "simulation": simulation, "now": 0})
    completions: dict[str, dict[str, Any]] = {}
    retries = 0

    def harvest(state: dict[str, Any]) -> None:
        for raw in state["simulation"].take_completions():
            completion_cycle = raw["depart"] if raw["depart"] >= 0 else state["now"]
            completions[raw["request_id"]] = {
                **raw,
                "accepted_memory_cycle": raw["arrive"],
                "observed_completion_memory_cycle": completion_cycle,
                "channel": state["channel"],
            }

    def advance(state: dict[str, Any], target: int) -> None:
        while state["now"] < target:
            if state["simulation"].pending:
                state["simulation"].tick(1)
                state["now"] += 1
            else:
                state["simulation"].tick(target - state["now"])
                state["now"] = target
            harvest(state)

    try:
        for request in requests:
            state = states[request["channel"]]
            target = ceil(request["issue_cycle"] * GLOBAL_CYCLE_PS / MEMORY_CYCLE_PS)
            advance(state, target)
            while not state["simulation"].try_send(
                request["request_id"], request["address"], request["is_write"],
                0, request["size_bytes"],
            ):
                retries += 1
                state["simulation"].tick(1)
                state["now"] += 1
                harvest(state)
        for state in states:
            while state["simulation"].pending:
                state["simulation"].tick(1)
                state["now"] += 1
                harvest(state)
        if len(completions) != len(requests):
            raise AssertionError(f"Ramulator completed {len(completions)}/{len(requests)} requests")
        per_channel = []
        for state in states:
            backend = RamulatorMemory(
                f"lpddr5_ch{state['channel']}", state["simulation"],
                memory_cycle_ps=MEMORY_CYCLE_PS, technology="LPDDR5",
            )
            per_channel.append({
                "channel": state["channel"],
                "final_memory_cycle": state["now"],
                "command_stats": backend.collect_command_stats(),
                "command_metrics": backend.command_metrics,
            })
    finally:
        for state in states:
            state["simulation"].finalize()
    return completions, {"queue_retries": retries, "per_channel": per_channel}


def _feedback(delays: dict[int, int]) -> dict[str, Any]:
    graph = build_dtree_partition_graph(
        batch=8, history_tokens=1024, trees_per_core=16, core_count=12,
        activation_model="explicit",
    )
    graph = add_shared_activation_stores(graph, 8)
    return schedule_dtree_partition(
        graph, core_count=12, dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256, leaf_fifo_kib=32, port_model="1rw",
        external_completion_latency_by_op=delays,
    )


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p72 = json.loads(P72.read_text(encoding="utf-8"))
    flow_path = ROOT / p72["flow_file"]
    flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
    selected = select_flows(flows)
    requests = build_request_trace(selected)
    request_path = WORK / "d12_dram_requests.jsonl"
    _jsonl(request_path, requests)
    completions, run_stats = run_ramulator(requests)
    completion_rows = []
    for request in requests:
        raw = completions[request["request_id"]]
        completion_rows.append({
            "request_id": request["request_id"],
            "flow_id": request["flow_id"],
            "op_id": request["op_id"],
            "address": request["address"],
            "issue_cycle": request["issue_cycle"],
            **raw,
        })
    completion_path = WORK / "d12_dram_completions.jsonl"
    _jsonl(completion_path, completion_rows)

    delays: dict[int, int] = {}
    flow_results = []
    for flow in selected:
        rows = [row for row in completion_rows if row["flow_id"] == flow["flow_id"]]
        assert len(rows) == flow["bytes"] // TX_BYTES
        completion_mem = max(row["observed_completion_memory_cycle"] for row in rows)
        completion_global = ceil(completion_mem * MEMORY_CYCLE_PS / GLOBAL_CYCLE_PS)
        extra = max(0, completion_global - flow["finish_cycle"])
        if extra:
            delays[flow["op_id"]] = extra
        read_latencies = [row["depart"] - row["arrive"] for row in rows if row["type_id"] == 0]
        flow_results.append({
            "flow_id": flow["flow_id"], "op_id": flow["op_id"], "op_name": flow["op_name"],
            "flow_type": flow["flow_type"], "bytes": flow["bytes"], "requests": len(rows),
            "start_cycle": flow["start_cycle"], "baseline_finish_cycle": flow["finish_cycle"],
            "ramulator_completion_memory_cycle": completion_mem,
            "ramulator_completion_global_cycle": completion_global,
            "extra_completion_delay_cycles": extra,
            "read_latency_memory_cycles_min": min(read_latencies) if read_latencies else None,
            "read_latency_memory_cycles_mean": sum(read_latencies) / len(read_latencies) if read_latencies else None,
            "read_latency_memory_cycles_max": max(read_latencies) if read_latencies else None,
        })

    baseline = json.loads(BASELINE_EVENT.read_text(encoding="utf-8"))
    feedback = _feedback(delays)
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == baseline[key]
    document = {
        "schema": "tvsim.qwen35_ramulator_flow_feedback.v1",
        "scope": {
            "candidate": "P4/SA1/D12/T16; one whole DRAM-read flow and one whole DRAM-write flow",
            "channels": "five independent x16 LPDDR5-6400 channels, 5 x 12.8 = 64 GB/s peak",
            "requests": "real byte-addressed 32-B try_send/tick/callback requests, paced at 128 B/global-cycle",
            "address_layout": "deterministic packed subset-private addresses with cacheline round-robin channels; not a final tensor map",
            "feedback": "one-pass per-operation external completion delay into D12; no joint NoC or iterative reinjection",
        },
        "input_sha256": {
            "P72": hashlib.sha256(P72.read_bytes()).hexdigest(),
            "P72_flows": hashlib.sha256(flow_path.read_bytes()).hexdigest(),
        },
        "request_count": len(requests),
        "request_file": str(request_path.relative_to(ROOT)),
        "request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "ramulator": run_stats,
        "flows": flow_results,
        "tvsim_feedback": {
            "delays_by_op": delays,
            "baseline_cycles": baseline["makespan_cycles_per_gdn_layer"],
            "feedback_cycles": feedback["makespan_cycles_per_gdn_layer"],
            "cycle_change": feedback["makespan_cycles_per_gdn_layer"] - baseline["makespan_cycles_per_gdn_layer"],
            "cycle_change_percent": 100 * (feedback["makespan_cycles_per_gdn_layer"] / baseline["makespan_cycles_per_gdn_layer"] - 1),
            "event": feedback,
        },
        "limitations": [
            "Only 192 requests from two flows are evaluated; large weight/state flows and full Lout remain open",
            "The packed subset-private address map does not model final tensor placement, address reuse or physical channel interleaving",
            "Five independent single-channel simulations match peak bandwidth but not a shared five-channel controller/PHY implementation",
            "No simultaneous BookSim2-Ramulator2 iteration, energy, thermal, sustained-service or candidate ranking is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P75 — Qwen3.5-9B Ramulator逐操作地址请求与TVSim回灌", "",
        "日期：2026-12-02  ", "状态：两个完整DRAM flow已拆成192个真实32-B地址请求，经5通道LPDDR5完成并将逐op延迟回灌D12。", "",
        "## 1. 配置与守恒", "",
        "- 5个独立x16 LPDDR5-6400通道，峰值合计64 GB/s，与事件模型128 B/global-cycle一致。",
        f"- 请求**{len(requests)}个**，全部完成；队列重试**{run_stats['queue_retries']}次**。",
        "- 地址为确定性的子集私有连续布局，按32-B cacheline轮转通道；不是最终tensor物理地址图。", "",
        "| flow | 类型 | requests | baseline finish | Ramulator finish | extra |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in flow_results:
        lines.append(
            f"| {row['flow_id']} | {row['flow_type']} | {row['requests']} | "
            f"{row['baseline_finish_cycle']} | {row['ramulator_completion_global_cycle']} | {row['extra_completion_delay_cycles']} |"
        )
    feedback_cycles = document["tvsim_feedback"]
    lines += [
        "", "## 2. TVSim回灌与边界", "",
        f"- D12 makespan：**{feedback_cycles['baseline_cycles']:,} → {feedback_cycles['feedback_cycles']:,} cycles**，变化**{feedback_cycles['cycle_change']:+d} cycles（{feedback_cycles['cycle_change_percent']:+.6f}%）**。",
        "- 仅两个操作收到外部完成延迟；DRAM/NoC bytes和操作数保持不变。",
        "- 这是两个flow的一次性回灌，不是完整权重/state/KV流量，也未与BookSim2同时迭代。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        f"- 请求：`{request_path.relative_to(ROOT)}`",
        f"- 完成：`{completion_path.relative_to(ROOT)}`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_ramulator_flow_feedback.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"flows": flow_results, "feedback": feedback_cycles, "ramulator": run_stats}, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
