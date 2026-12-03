"""P76: same-protocol paced NoC prefix feedback for four Top8 D-tree candidates.

Each row uses its real P/D/T configuration, candidate-specific anynet and actual
operation scheduler. Only the early whole-flow prefix capped at 256 flows/4096
packets enters BookSim2. The resulting one-pass sensitivity is not a full-trace
performance ranking.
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
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim, select_trace_prefix
from model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract import endpoint_mesh
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
P72 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/qwen35_candidate_noc_compare_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p76_Qwen35_Top8四候选NoC前缀回灌对照_20261202.md"
WORK = OUTPUT.parent / "artifacts"
P72_EVENT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/artifacts/d12_event_with_trace.json"
CONFIGS = [
    {"name": "p1_sa1_d4t8_fixed_prefill", "p": 1, "d": 4, "trees": 8},
    {"name": "p1_sa1_d8t16_fixed_prefill", "p": 1, "d": 8, "trees": 16},
    {"name": "p4_sa1_d12t16_fixed_prefill", "p": 4, "d": 12, "trees": 16},
    {"name": "p4_sa1_d16t16_fixed_prefill", "p": 4, "d": 16, "trees": 16},
]


def _graph(d: int, trees: int) -> list[dict[str, Any]]:
    graph = build_dtree_partition_graph(
        batch=8, history_tokens=1024, trees_per_core=trees, core_count=d,
        activation_model="explicit",
    )
    return add_shared_activation_stores(graph, 8)


def _schedule(graph: list[dict[str, Any]], d: int, collect_trace: bool = False,
              delays: dict[int, int] | None = None) -> dict[str, Any]:
    return schedule_dtree_partition(
        graph, core_count=d, dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256, leaf_fifo_kib=32, port_model="1rw",
        collect_trace=collect_trace, noc_completion_latency_by_op=delays,
    )


def _export_flows(graph: list[dict[str, Any]], event: dict[str, Any], p: int, d: int) -> list[dict[str, Any]]:
    shared = p + d
    mc = shared + 1
    starts = [row for row in event["trace_events"] if row["event"] == "start"]
    finishes = {row["op_id"]: row for row in event["trace_events"] if row["event"] == "finish"}
    flows = []
    for start in starts:
        if not (start["external_bytes"] or start["activation_bytes"]):
            continue
        op = graph[start["op_id"]]
        core = p + op["core"]
        if start["external_bytes"]:
            is_write = op.get("external_direction", "read") == "write"
            kind = "dram_write" if is_write else "dram_read"
            source, destination = (core, mc) if is_write else (mc, core)
            size = start["external_bytes"]
        else:
            is_write = op.get("activation_direction", "read") == "write"
            kind = "shared_activation_write" if is_write else "shared_activation_read"
            source, destination = (core, shared) if is_write else (shared, core)
            size = start["activation_bytes"]
        flows.append({
            "flow_id": f"f{len(flows):08d}", "op_id": op["id"], "op_name": op["name"],
            "flow_type": kind, "source": source, "destination": destination, "bytes": size,
            "packet_count_256B": ceil(size / 256), "start_cycle": start["cycle"],
            "finish_cycle": finishes[op["id"]]["cycle"],
            "leaf_occupancy_cycles": start["leaf_occupancy_cycles"],
            "service_cycles": start["service_cycles"],
        })
    assert sum(row["bytes"] for row in flows) == event["noc_leaf_bytes"]
    return flows


def _baseline(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], Path]:
    name = config["name"]
    event_path = WORK / name / "baseline_event.json"
    flow_path = WORK / name / "noc_flows.jsonl"
    event_path.parent.mkdir(parents=True, exist_ok=True)
    if name == "p4_sa1_d12t16_fixed_prefill":
        event = json.loads(P72_EVENT.read_text(encoding="utf-8"))
        p72 = json.loads(P72.read_text(encoding="utf-8"))
        flow_path = ROOT / p72["flow_file"]
        flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
        graph = _graph(config["d"], config["trees"])
        return graph, event, flows, flow_path
    if event_path.is_file() and flow_path.is_file():
        event = json.loads(event_path.read_text(encoding="utf-8"))
        flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
        graph = _graph(config["d"], config["trees"])
        return graph, event, flows, flow_path
    graph = _graph(config["d"], config["trees"])
    event = _schedule(graph, config["d"], collect_trace=True)
    flows = _export_flows(graph, event, config["p"], config["d"])
    with flow_path.open("w", encoding="utf-8") as handle:
        for flow in flows:
            handle.write(json.dumps(flow, separators=(",", ":")) + "\n")
    event_summary = dict(event)
    event_summary["trace_events"] = []
    _write(event_path, event_summary)
    return graph, event, flows, flow_path


def _run_candidate(config: dict[str, Any]) -> dict[str, Any]:
    name, p, d = config["name"], config["p"], config["d"]
    graph, baseline, flows, flow_path = _baseline(config)
    topology = endpoint_mesh(p, d)
    network_text = topology.pop("network_text")
    candidate_work = WORK / name
    candidate_work.mkdir(parents=True, exist_ok=True)
    network_path = candidate_work / "anynet.net"
    network_path.write_text(network_text, encoding="utf-8")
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
        "paced_prefix", rows, network_path, sample_period,
        completion=True, work=candidate_work,
    )
    completion_path = candidate_work / "paced_prefix_completions.csv"
    completions = _completions(completion_path)
    assert set(completions) == set(range(len(selected)))
    delays: dict[int, int] = {}
    flow_results = []
    for flow_id, flow in enumerate(selected):
        completion = completions[flow_id]
        assert completion["accepted_packets"] == flow["packet_count_256B"]
        extra = max(0, completion["completion_cycle"] - flow["finish_cycle"])
        if extra:
            delays[flow["op_id"]] = extra
        flow_results.append({
            "flow_id": flow["flow_id"], "op_id": flow["op_id"],
            "start_cycle": flow["start_cycle"], "baseline_finish_cycle": flow["finish_cycle"],
            "booksim_completion_cycle": completion["completion_cycle"],
            "extra_completion_delay_cycles": extra,
        })
    feedback = _schedule(graph, d, delays=delays)
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == baseline[key]
    booksim.update({
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "flow_results": flow_results,
    })
    return {
        "configuration": name, "p_cores": p, "d_cores": d, "trees_per_core": config["trees"],
        "network": topology,
        "baseline_cycles": baseline["makespan_cycles_per_gdn_layer"],
        "feedback_cycles": feedback["makespan_cycles_per_gdn_layer"],
        "cycle_change": feedback["makespan_cycles_per_gdn_layer"] - baseline["makespan_cycles_per_gdn_layer"],
        "cycle_change_percent": 100 * (feedback["makespan_cycles_per_gdn_layer"] / baseline["makespan_cycles_per_gdn_layer"] - 1),
        "full_event_flow_count": len(flows),
        "full_event_packets": sum(row["packet_count_256B"] for row in flows),
        "full_event_noc_bytes": baseline["noc_leaf_bytes"],
        "selected_bytes": sum(row["bytes"] for row in selected),
        "delayed_operation_count": len(delays),
        "delays_by_op": delays,
        "booksim": booksim,
        "flow_file": str(flow_path.relative_to(ROOT)),
        "flow_sha256": hashlib.sha256(flow_path.read_bytes()).hexdigest(),
        "feedback_event": feedback,
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    top8_names = {row["configuration"] for row in p67["top8"]}
    assert {row["name"] for row in CONFIGS} <= top8_names
    results = []
    for config in CONFIGS:
        print(f"P76 running {config['name']}", flush=True)
        results.append(_run_candidate(config))
    d12 = next(row for row in results if row["configuration"] == "p4_sa1_d12t16_fixed_prefill")
    assert d12["baseline_cycles"] == 71940033
    document = {
        "schema": "tvsim.qwen35_candidate_noc_compare.v1",
        "scope": {
            "coverage": "four P67 Top8 configurations with their real P/D/T values and candidate-specific anynet",
            "protocol": "same early whole-flow prefix cap, 256-B one-flit packets, leaf-occupancy pacing and per-op one-pass feedback",
            "status": "small-prefix NoC sensitivity comparison, not full-trace performance ranking or final candidate selection",
        },
        "input_sha256": {
            "P67": hashlib.sha256(P67.read_bytes()).hexdigest(),
            "P72": hashlib.sha256(P72.read_bytes()).hexdigest(),
        },
        "results": results,
        "limitations": [
            "At most 4,096 early packets per candidate are simulated; later weight, activation and KV traffic is absent",
            "Each feedback run changes TVSim completion timing once without regenerating and reinjecting downstream BookSim traffic",
            "Candidate anynet placement is an interface topology, not a calibrated floorplan, NoC area or power model",
            "No Ramulator2, energy, thermal, sustained-service or global-optimum conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P76 — Qwen3.5-9B Top8四候选NoC前缀回灌对照", "",
        "日期：2026-12-02  ", "状态：四个Top8配置均按真实P/D/T、独立anynet和相同前缀协议完成BookSim2→TVSim一次性回灌。", "",
        "| 配置 | 全事件cycles | 前缀flows/packets | packet/network latency | 回灌cycles | Δcycles |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['configuration']} | {row['baseline_cycles']:,} | "
            f"{row['booksim']['flow_count']}/{row['booksim']['scheduled_packets']} | "
            f"{row['booksim']['packet_latency_average_cycles']:.3f}/{row['booksim']['network_latency_average_cycles']:.3f} | "
            f"{row['feedback_cycles']:,} | {row['cycle_change']:+d} |"
        )
    lines += [
        "", "所有候选的反馈前后DRAM bytes、NoC bytes和operation count均守恒。D12基线精确复现P72的71,940,033 cycles。", "",
        "这些差异只覆盖每个候选最早的一小组flow，不能据此排列完整Decode性能或重新选择Top8。后续仍需覆盖代表性流量窗口、完整trace成本评估及热仿真。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 各候选事件、流量、anynet、完成CSV和日志：`model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_candidate_noc_compare",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_candidate_noc_compare.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps([{key: value for key, value in row.items() if key not in {"booksim", "feedback_event"}} for row in results], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
