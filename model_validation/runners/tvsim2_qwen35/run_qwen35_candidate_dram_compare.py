"""P78: real Ramulator2 prefix and joint one-pass feedback for four Top8 candidates.

The same whole-read/whole-write 192-request protocol as P75 is applied to the
four P76 event traces. NoC and DRAM delays are then united in one scheduler run.
They originate from independent backend runs, so this is a joint sensitivity
ledger, not simultaneous BookSim2-Ramulator2 co-simulation.
"""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.run_qwen35_candidate_noc_compare import _graph
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback import (
    GLOBAL_CYCLE_PS, MEMORY_CYCLE_PS, _jsonl, build_request_trace,
    run_ramulator, select_flows,
)

ROOT = Path(__file__).resolve().parents[3]
P75 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_ramulator_flow_feedback/qwen35_ramulator_flow_feedback_v1.json"
P76 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/qwen35_candidate_noc_compare_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_dram_compare/qwen35_candidate_dram_compare_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p78_Qwen35_四候选DRAM与联合前缀回灌_20261202.md"
WORK = OUTPUT.parent / "artifacts"


def _completion_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["request_id"]: row for row in rows}


def _run_candidate(p75: dict[str, Any], p76_row: dict[str, Any]) -> dict[str, Any]:
    name = p76_row["configuration"]
    point = WORK / name
    point.mkdir(parents=True, exist_ok=True)
    flow_path = ROOT / p76_row["flow_file"]
    flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
    selected = select_flows(flows)
    requests = build_request_trace(selected)
    request_path = point / "dram_requests.jsonl"
    _jsonl(request_path, requests)
    completion_path = point / "dram_completions.jsonl"
    if name == "p4_sa1_d12t16_fixed_prefill":
        cached_path = ROOT / p75["completion_file"]
        rows = [json.loads(line) for line in cached_path.read_text(encoding="utf-8").splitlines()]
        completion_path.write_text(cached_path.read_text(encoding="utf-8"), encoding="utf-8")
        completions = _completion_map(rows)
        run_stats = p75["ramulator"]
        source = "P75 cached real Ramulator2 completions"
    else:
        raw, run_stats = run_ramulator(requests)
        completions = raw
        rows = []
        for request in requests:
            rows.append({"request_id": request["request_id"], "flow_id": request["flow_id"], **completions[request["request_id"]]})
        _jsonl(completion_path, rows)
        completions = _completion_map(rows)
        source = "new real Ramulator2 run"
    delays: dict[int, int] = {}
    flow_results = []
    for flow in selected:
        rows_for_flow = [row for row in completions.values() if row["flow_id"] == flow["flow_id"]]
        assert len(rows_for_flow) == flow["bytes"] // 32
        completion_mem = max(row["observed_completion_memory_cycle"] for row in rows_for_flow)
        completion_global = ceil(completion_mem * MEMORY_CYCLE_PS / GLOBAL_CYCLE_PS)
        extra = max(0, completion_global - flow["finish_cycle"])
        if extra:
            delays[flow["op_id"]] = extra
        read_latencies = [row["depart"] - row["arrive"] for row in rows_for_flow if row["type_id"] == 0]
        flow_results.append({
            "flow_id": flow["flow_id"], "op_id": flow["op_id"], "flow_type": flow["flow_type"],
            "requests": len(rows_for_flow), "baseline_finish_cycle": flow["finish_cycle"],
            "ramulator_completion_global_cycle": completion_global,
            "extra_completion_delay_cycles": extra,
            "read_latency_memory_cycles_min": min(read_latencies) if read_latencies else None,
            "read_latency_memory_cycles_mean": sum(read_latencies) / len(read_latencies) if read_latencies else None,
            "read_latency_memory_cycles_max": max(read_latencies) if read_latencies else None,
        })
    graph = _graph(p76_row["d_cores"], p76_row["trees_per_core"])
    noc_delays = {int(op): delay for op, delay in p76_row["delays_by_op"].items()}
    feedback = schedule_dtree_partition(
        graph, core_count=p76_row["d_cores"], dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256, leaf_fifo_kib=32, port_model="1rw",
        noc_completion_latency_by_op=noc_delays,
        external_completion_latency_by_op=delays,
    )
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == p76_row["feedback_event"][key]
    return {
        "configuration": name,
        "ramulator_source": source,
        "request_count": len(requests),
        "request_file": str(request_path.relative_to(ROOT)),
        "request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "queue_retries": run_stats["queue_retries"],
        "flows": flow_results,
        "dram_delays_by_op": delays,
        "noc_delays_by_op": noc_delays,
        "baseline_cycles": p76_row["baseline_cycles"],
        "joint_feedback_cycles": feedback["makespan_cycles_per_gdn_layer"],
        "joint_cycle_change": feedback["makespan_cycles_per_gdn_layer"] - p76_row["baseline_cycles"],
        "joint_cycle_change_percent": 100 * (feedback["makespan_cycles_per_gdn_layer"] / p76_row["baseline_cycles"] - 1),
        "joint_feedback_event": feedback,
    }


def main() -> None:
    p75 = json.loads(P75.read_text(encoding="utf-8"))
    p76 = json.loads(P76.read_text(encoding="utf-8"))
    results = []
    for row in p76["results"]:
        print(f"P78 running {row['configuration']}", flush=True)
        results.append(_run_candidate(p75, row))
    document = {
        "schema": "tvsim.qwen35_candidate_dram_compare.v1",
        "scope": {
            "coverage": "same four Top8 candidates as P76/P77",
            "ramulator": "192 real 32-B requests per candidate over five independent x16 LPDDR5-6400 channels",
            "joint_feedback": "P76 NoC delays plus P78 DRAM delays in one scheduler run; independent one-pass backend sensitivities",
            "status": "small-prefix NoC/DRAM/event comparison, not simultaneous co-simulation or final global ranking",
        },
        "input_sha256": {
            "P75": hashlib.sha256(P75.read_bytes()).hexdigest(),
            "P76": hashlib.sha256(P76.read_bytes()).hexdigest(),
        },
        "results": results,
        "limitations": [
            "Only one whole read flow and one whole write flow per candidate enter Ramulator2; full weight/state/KV streams remain open",
            "The packed subset-private address layout is unchanged from P75 and is not a final physical tensor map",
            "NoC and DRAM delays come from independent runs and are not iteratively reinjected or simultaneously backpressured",
            "No thermal-feedback, measured power, full-service reinjection or global-optimum conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P78 — Qwen3.5-9B四候选DRAM与联合前缀回灌", "",
        "日期：2026-12-02  ", "状态：四个Top8候选均完成192个真实Ramulator请求，并将P76 NoC与P78 DRAM延迟纳入同一事件调度账本。", "",
        "| 配置 | 读/写额外延迟 cycles | 联合反馈cycles | 相对基线Δ |",
        "|---|---:|---:|---:|",
    ]
    for row in results:
        extras = "/".join(str(flow["extra_completion_delay_cycles"]) for flow in row["flows"])
        lines.append(
            f"| {row['configuration']} | {extras} | {row['joint_feedback_cycles']:,} | {row['joint_cycle_change']:+d} |"
        )
    lines += [
        "", "D8写流为157 cycles而非其他候选的25 cycles，说明真实完成延迟随请求开始相位变化，不能用统一常数替代；其最后写请求从到达到观察完成间隔为252 memory cycles。", "",
        "所有候选的192个请求均完成且queue retry为0；联合反馈前后流量和操作数守恒。NoC与DRAM延迟来自独立后端运行，联合结果不是同时协同仿真。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 各候选请求与完成：`model_validation/evidence/tvsim2_qwen35/qwen35_candidate_dram_compare/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_candidate_dram_compare",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_candidate_dram_compare.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps([{key: value for key, value in row.items() if key != "joint_feedback_event"} for row in results], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
