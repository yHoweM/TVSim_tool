"""P74: paced BookSim2 flows, per-flow completion export and one-pass TVSim feedback.

The six-column trace adds leaf-occupancy pacing and a numeric flow identity to
P73. The same seven whole P72 flows are used for a controlled comparison. Extra
completion delay beyond each original finish is fed back only to those flows;
this is a one-pass prefix sensitivity, not a full-trace iterative coupling.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import add_shared_activation_stores
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim, select_trace_prefix
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P71 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_flow_contract/qwen35_noc_flow_contract_v1.json"
P72 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"
P73 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_booksim_trace_smoke/qwen35_booksim_trace_smoke_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_booksim_flow_feedback/qwen35_booksim_flow_feedback_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p74_Qwen35_逐Flow限速完成与TVSim回灌_20261202.md"
WORK = OUTPUT.parent / "artifacts"
BASELINE_EVENT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/artifacts/d12_event_with_trace.json"


def _completions(path: Path) -> dict[int, dict[str, int]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        int(row["flow_id"]): {key: int(value) for key, value in row.items() if key != "flow_id"}
        for row in rows
    }


def _feedback_event(delays: dict[int, int]) -> dict[str, Any]:
    graph = build_dtree_partition_graph(
        batch=8, history_tokens=1024, trees_per_core=16, core_count=12,
        activation_model="explicit",
    )
    graph = add_shared_activation_stores(graph, 8)
    return schedule_dtree_partition(
        graph, core_count=12, dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256, leaf_fifo_kib=32, port_model="1rw",
        noc_completion_latency_by_op=delays,
    )


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p71 = json.loads(P71.read_text(encoding="utf-8"))
    p72 = json.loads(P72.read_text(encoding="utf-8"))
    p73 = json.loads(P73.read_text(encoding="utf-8"))
    contract = next(row for row in p71["candidates"] if row["configuration"] == "p4_sa1_d12t16_fixed_prefill")
    network_path = ROOT / contract["network_file"]

    directed_rows = [
        (0, 17, 4, 2, 8, 100),
        (1, 4, 16, 1, 2, 101),
        (3, 17, 5, 1, 2, 102),
    ]
    directed = _run_booksim(
        "directed_paced", directed_rows, network_path, 64,
        watch=True, completion=True, work=WORK,
    )
    # The overlapping later flow waits behind the paced head flow on source 17.
    expected_events = [(17, 0, 0), (4, 1, 1), (17, 2, 4), (17, 3, 5)]
    assert directed["injection_events_source_pid_cycle"] == expected_events
    directed_completion_path = WORK / "directed_paced_completions.csv"
    directed_completions = _completions(directed_completion_path)
    assert set(directed_completions) == {100, 101, 102}
    assert directed_completions[100]["expected_packets"] == 2
    assert directed_completions[100]["accepted_packets"] == 2
    directed["completion_file"] = str(directed_completion_path.relative_to(ROOT))

    flow_path = ROOT / p72["flow_file"]
    flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
    selected = select_trace_prefix(flows)
    rows = []
    for flow_id, flow in enumerate(selected):
        assert flow["leaf_occupancy_cycles"] >= flow["packet_count_256B"]
        rows.append((
            flow["start_cycle"], flow["source"], flow["destination"],
            flow["packet_count_256B"], flow["leaf_occupancy_cycles"], flow_id,
        ))
    sample_period = max(row[0] + row[4] for row in rows) + sum(row[3] for row in rows) + 1024
    booksim = _run_booksim(
        "d12_paced_prefix", rows, network_path, sample_period,
        completion=True, work=WORK,
    )
    completion_path = WORK / "d12_paced_prefix_completions.csv"
    completions = _completions(completion_path)
    assert set(completions) == set(range(len(selected)))
    delays: dict[int, int] = {}
    flow_results = []
    for flow_id, flow in enumerate(selected):
        completion = completions[flow_id]
        assert completion["expected_packets"] == flow["packet_count_256B"]
        assert completion["accepted_packets"] == flow["packet_count_256B"]
        assert completion["first_injection_cycle"] == flow["start_cycle"]
        extra = max(0, completion["completion_cycle"] - flow["finish_cycle"])
        if extra:
            delays[flow["op_id"]] = extra
        flow_results.append({
            "flow_index": flow_id,
            "flow_id": flow["flow_id"],
            "op_id": flow["op_id"],
            "op_name": flow["op_name"],
            "scheduled_packets": flow["packet_count_256B"],
            "start_cycle": flow["start_cycle"],
            "baseline_finish_cycle": flow["finish_cycle"],
            "leaf_occupancy_cycles": flow["leaf_occupancy_cycles"],
            "booksim_first_injection_cycle": completion["first_injection_cycle"],
            "booksim_completion_cycle": completion["completion_cycle"],
            "extra_completion_delay_cycles": extra,
        })
    booksim.update({
        "trace_format": "start source destination packets leaf_occupancy_cycles numeric_flow_id",
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "flow_results": flow_results,
        "unpaced_p73_packet_latency_average_cycles": p73["real_trace_prefix"]["packet_latency_average_cycles"],
    })

    baseline = json.loads(BASELINE_EVENT.read_text(encoding="utf-8"))
    feedback = _feedback_event(delays)
    assert baseline["makespan_cycles_per_gdn_layer"] == p72["event_makespan_cycles"]
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == baseline[key]
    feedback_summary = {
        "method": "extra_delay = max(0, BookSim completion - P72 baseline finish); only seven selected op IDs receive delay",
        "delayed_operation_count": len(delays),
        "delays_by_op": delays,
        "baseline_cycles": baseline["makespan_cycles_per_gdn_layer"],
        "feedback_cycles": feedback["makespan_cycles_per_gdn_layer"],
        "cycle_change": feedback["makespan_cycles_per_gdn_layer"] - baseline["makespan_cycles_per_gdn_layer"],
        "cycle_change_percent": 100 * (feedback["makespan_cycles_per_gdn_layer"] / baseline["makespan_cycles_per_gdn_layer"] - 1),
        "bytes_and_operation_count_conserved": True,
        "event": feedback,
    }

    document = {
        "schema": "tvsim.qwen35_booksim_flow_feedback.v1",
        "scope": {
            "candidate": "P4/SA1/D12/T16, same seven whole P72 flows as P73",
            "pacing": "packet k starts at start + floor(k * leaf_occupancy / packet_count), one packet per source per cycle",
            "completion": "BookSim2 writes one CSV row per numeric flow after all packets retire",
            "feedback": "one-pass per-operation extra completion delay into the real D12 event scheduler; no updated-trace reinjection",
            "status": "paced prefix and per-flow TVSim feedback smoke, not full-trace or cross-candidate ranking",
        },
        "input_sha256": {
            "P71": hashlib.sha256(P71.read_bytes()).hexdigest(),
            "P72": hashlib.sha256(P72.read_bytes()).hexdigest(),
            "P72_flows": hashlib.sha256(flow_path.read_bytes()).hexdigest(),
            "P73": hashlib.sha256(P73.read_bytes()).hexdigest(),
        },
        "directed_pacing_check": directed,
        "booksim": booksim,
        "tvsim_feedback": feedback_summary,
        "limitations": [
            "Only seven early flows and 3,872 packets are simulated; full-trace traffic and runtime remain open",
            "Feedback is one-pass and changes TVSim timing without regenerating/reinjecting the dependent downstream BookSim trace",
            "The original P72 service/leaf occupancy remains unchanged; only completion timing receives extra delay",
            "No Ramulator2, energy, area, thermal, sustained-service or final-candidate conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P74 — Qwen3.5-9B逐Flow限速完成与TVSim回灌", "",
        "日期：2026-12-02  ", "状态：BookSim2已支持leaf-occupancy pacing和逐flow完成CSV；同一真实前缀的额外完成延迟已逐op回灌D12事件调度。", "",
        "## 1. 格式与定向检查", "",
        "- 新六列格式为`start source destination packets leaf_occupancy_cycles flow_id`；旧四列仍兼容并默认连续注入。",
        "- 第k个packet的计划周期为`start + floor(k × pacing / packets)`，k从0开始；每源每周期最多一包。",
        f"- 定向flow 100含2 packets/8 cycles，实际两包在0和4周期注入；完整watch顺序为`{expected_events}`。",
        "- 三条定向flow均在CSV中完成且expected/accepted一致。", "",
        "## 2. 真实前缀逐流结果", "",
        f"- 与P73完全相同的7条flow、3,872 packets； pacing使用P72原始leaf occupancy。",
        f"- 平均packet/network延迟：**{booksim['packet_latency_average_cycles']:.6f}/{booksim['network_latency_average_cycles']:.6f} cycles**。",
        f"- P73未限速packet平均延迟为{booksim['unpaced_p73_packet_latency_average_cycles']:.6f} cycles；两者注入包络不同，不能把差值解释为NoC架构优化。", "",
        "| flow | start | baseline finish | BookSim completion | extra delay |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in flow_results:
        lines.append(
            f"| {row['flow_id']} | {row['start_cycle']} | {row['baseline_finish_cycle']} | "
            f"{row['booksim_completion_cycle']} | {row['extra_completion_delay_cycles']} |"
        )
    lines += [
        "", "## 3. 一次性TVSim回灌", "",
        f"- 对7个选中op按`max(0, BookSim completion − baseline finish)`增加完成延迟；非零延迟op共**{len(delays)}个**。",
        f"- D12 makespan：**{feedback_summary['baseline_cycles']:,} → {feedback_summary['feedback_cycles']:,} cycles**，变化**{feedback_summary['cycle_change']:+,} cycles（{feedback_summary['cycle_change_percent']:+.6f}%）**。",
        "- DRAM bytes、NoC bytes和operation count完全不变；链路/leaf occupancy不延长。", "",
        "## 4. 边界、证据与复现", "",
        "- 这是一次性前缀反馈；下游事件时序改变后尚未重新生成并注入新BookSim trace，不能称为全trace迭代闭环。",
        "- 未覆盖完整36,694,272 packets，也未产生Ramulator、能耗、热或候选排名结论。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- trace、配置、完成CSV和日志：`model_validation/evidence/tvsim2_qwen35/qwen35_booksim_flow_feedback/artifacts/`", "",
        "```bash",
        "make -C third_party/booksim2/src -j4",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_booksim_flow_feedback.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"booksim": booksim, "tvsim_feedback": feedback_summary}, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
