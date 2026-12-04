"""P88: replay three complete dependent service requests with P87 causal delays."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_joint_fixed_point import _schedule
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import (
    _delay_rows,
    _export_flows,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P87 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/qwen35_fulltrace_causal_fixed_point_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_replay/qwen35_service_chain_replay_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p88_Qwen35_三请求完整服务链重放_20261204.md"
REQUEST_COUNT = 3


def _graph() -> list[dict[str, Any]]:
    specifications = [
        ("XLoad", "x_load", "dma", 16, "read"),
        ("SharedWeight", "input_projection", "sa", 32, "read"),
        ("XStore", "x_store", "dma", 16, "write"),
        ("XLoad", "x_load", "dma", 16, "read"),
    ]
    graph = []
    for request in range(REQUEST_COUNT):
        base = request * 4
        for local, (suffix, kind, engine, kib, direction) in enumerate(specifications):
            deps = [base + local - 1] if local else ([base - 1] if request else [])
            graph.append({
                "id": base + local,
                "name": f"Request{request}_Stage{local}_{suffix}",
                "kind": kind,
                "engine": engine,
                "duration": 1,
                "deps": deps,
                "succs": [],
                "external": True,
                "external_transfer_kib": kib,
                "external_direction": direction,
                "weight_consumer_bytes_per_cycle": 128,
                "service_request_id": request,
                "service_local_op_id": local,
            })
    for op in graph:
        for dep in op["deps"]:
            graph[dep]["succs"].append(op["id"])
    return graph


def _replicate_delays(rows: list[dict[str, int]]) -> dict[tuple[int, int], int]:
    delays = {}
    for request in range(REQUEST_COUNT):
        for row in rows:
            delays[(row["core"], request * 4 + row["op_id"])] = row["delay_cycles"]
    return delays


def _request_completions(event: dict[str, Any]) -> list[dict[str, int]]:
    completions = []
    for request in range(REQUEST_COUNT):
        starts = [
            row for row in event["trace_events"]
            if row["event"] == "start" and row["op_id"] // 4 == request
        ]
        finishes = [
            row for row in event["trace_events"]
            if row["event"] == "finish" and row["op_id"] // 4 == request
        ]
        assert len(starts) == len(finishes) == 8
        completions.append({
            "request_id": request,
            "first_start_cycle": min(row["cycle"] for row in starts),
            "last_finish_cycle": max(row["cycle"] for row in finishes),
            "operation_count": len(finishes),
        })
    for previous, current in zip(completions, completions[1:]):
        assert current["first_start_cycle"] >= previous["last_finish_cycle"]
    return completions


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    p87 = json.loads(P87.read_text(encoding="utf-8"))
    graph = _graph()
    baseline = _schedule(graph, {}, {})
    noc_delays = _replicate_delays(p87["fixed_point_noc_delays"])
    dram_delays = _replicate_delays(p87["fixed_point_dram_delays"])
    feedback = _schedule(graph, noc_delays, dram_delays)
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == baseline[key]
    flows = _export_flows(graph, feedback)
    completions = _request_completions(feedback)
    document = {
        "schema": "tvsim.qwen35_service_chain_replay.v1",
        "scope": {
            "status": "three complete four-operation request graphs are replayed as one dependent service chain on two P cores",
            "dependency": "request 0 stages 0..3 -> request 1 stages 0..3 -> request 2 stages 0..3; all operations execute on both cores",
            "backend": "P87 fixed-point per-core/op causal delay maps are replicated to each request-local op ID; no new BookSim2 or Ramulator2 run",
            "coverage": "sequential multi-request scheduler replay only; not overlapping arrivals, production Qwen3.5-9B service or candidate ranking",
        },
        "input_sha256": {"P87": hashlib.sha256(P87.read_bytes()).hexdigest()},
        "request_count": REQUEST_COUNT,
        "operations_per_core": len(graph),
        "operation_count": feedback["operation_count"],
        "flow_count": len(flows),
        "packet_count": sum(flow["packet_count_256B"] for flow in flows),
        "noc_leaf_bytes": feedback["noc_leaf_bytes"],
        "dram_total_bytes": feedback["dram_total_bytes"],
        "cached_backend_request_count_per_request": p87["reduced_trace"]["dram_request_count"],
        "cached_backend_request_count_total": (
            REQUEST_COUNT * p87["reduced_trace"]["dram_request_count"]
        ),
        "baseline_cycles": baseline["makespan_cycles_per_gdn_layer"],
        "feedback_cycles": feedback["makespan_cycles_per_gdn_layer"],
        "cycle_change": feedback["makespan_cycles_per_gdn_layer"] - baseline["makespan_cycles_per_gdn_layer"],
        "isolated_p87_cycles": p87["fixed_point_cycles"],
        "chain_vs_isolated_sum_cycles": (
            feedback["makespan_cycles_per_gdn_layer"]
            - REQUEST_COUNT * p87["fixed_point_cycles"]
        ),
        "request_completions": completions,
        "replicated_noc_delays": _delay_rows(noc_delays),
        "replicated_dram_delays": _delay_rows(dram_delays),
        "baseline_event": baseline,
        "feedback_event": feedback,
        "limitations": [
            "Backend delays are cached from the P87 single-request reduced graph and are not regenerated on the three-request trace",
            "The chain models dependent sequential service without overlapping arrivals, queueing policy, CFG branches or variable Lout",
            "The synthetic requests do not establish production Qwen latency, throughput, energy, thermal behavior or candidate ranking",
            "Shared controller/PHY, final tensor addresses and beat/request-level backend coupling remain open",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P88 — Qwen3.5-9B三请求完整服务链重放", "",
        "日期：2026-12-04  ",
        "状态：三个完整四操作请求已串成单一依赖服务链，并用P87因果不动点延迟完成事件重放。", "",
        "## 1. 为什么需要这个实验", "",
        "P85–P87只处理单请求缩小图。本轮验证多请求本地op ID映射、跨请求依赖、逐请求完成和流量守恒，为后续更完整服务重放建立可复算基线。", "",
        "## 2. 配置", "",
        "- 两个P核；每请求均为`XLoad → SharedWeight → XStore → XLoad`，下一请求首操作依赖上一请求末操作。",
        "- P87逐core/op NoC与DRAM不动点延迟按`request × 4 + local_op`复制；本轮不重新运行BookSim2或Ramulator2。",
        f"- 全链共**{len(graph)} ops/core / {feedback['operation_count']} core-ops / {len(flows)} flows / {document['packet_count']} packets**。",
        f"- 对应P87缓存后端请求上下文为**{document['cached_backend_request_count_total']}个DRAM请求**，但这些请求没有在本轮重新执行。", "",
        "## 3. 结果", "",
        f"- makespan **{baseline['makespan_cycles_per_gdn_layer']:,} → {feedback['makespan_cycles_per_gdn_layer']:,} cycles（{document['cycle_change']:+,}）**。",
        f"- 三个P87单请求不动点直接求和为**{REQUEST_COUNT * p87['fixed_point_cycles']:,} cycles**；服务链与其差值**{document['chain_vs_isolated_sum_cycles']:+,} cycles**。",
        f"- NoC **{feedback['noc_leaf_bytes']:,} bytes**、DRAM **{feedback['dram_total_bytes']:,} bytes**；反馈前后完全守恒。", "",
        "| 请求 | 首个start | 最后finish | core-ops |",
        "|---|---:|---:|---:|",
    ]
    for row in completions:
        lines.append(
            f"| {row['request_id']} | {row['first_start_cycle']:,} | "
            f"{row['last_finish_cycle']:,} | {row['operation_count']} |"
        )
    lines += [
        "", "## 4. 边界与证据", "",
        "- 这是使用缓存延迟的**顺序多请求调度重放**，不是三请求联合后端仿真；未覆盖重叠到达、排队策略、CFG或可变Lout。",
        "- 缩小合成请求不产生生产Qwen延迟、吞吐、能耗、温度或候选排名结论。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_service_chain_replay",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_service_chain_replay.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "requests": REQUEST_COUNT,
        "flows": len(flows),
        "packets": document["packet_count"],
        "baseline_cycles": document["baseline_cycles"],
        "feedback_cycles": document["feedback_cycles"],
        "chain_vs_isolated_sum_cycles": document["chain_vs_isolated_sum_cycles"],
        "request_completions": completions,
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
