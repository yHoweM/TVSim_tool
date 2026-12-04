from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_joint_fixed_point import _schedule
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import _export_flows
from model_validation.runners.tvsim2_qwen35.run_qwen35_service_chain_replay import (
    _graph,
    _replicate_delays,
    _request_completions,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_replay/qwen35_service_chain_replay_v1.json"
P87 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/qwen35_fulltrace_causal_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p88_Qwen35_三请求完整服务链重放_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P88 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p88_graph_has_three_complete_dependent_requests() -> None:
    graph = _graph()
    assert len(graph) == 12
    assert [op["id"] for op in graph] == list(range(12))
    for request in range(3):
        ops = graph[request * 4:request * 4 + 4]
        assert [op["service_request_id"] for op in ops] == [request] * 4
        assert [op["service_local_op_id"] for op in ops] == list(range(4))
        for local in range(1, 4):
            assert ops[local]["deps"] == [request * 4 + local - 1]
    assert graph[0]["deps"] == []
    assert graph[4]["deps"] == [3]
    assert graph[8]["deps"] == [7]
    assert graph[3]["succs"] == [4]
    assert graph[7]["succs"] == [8]


def test_p88_delay_replication_preserves_core_and_local_op_identity() -> None:
    p87 = json.loads(P87.read_text(encoding="utf-8"))
    noc = _replicate_delays(p87["fixed_point_noc_delays"])
    dram = _replicate_delays(p87["fixed_point_dram_delays"])
    assert len(noc) == len(dram) == 24
    for source in p87["fixed_point_noc_delays"]:
        for request in range(3):
            assert noc[(source["core"], request * 4 + source["op_id"])] == source["delay_cycles"]
    for source in p87["fixed_point_dram_delays"]:
        for request in range(3):
            assert dram[(source["core"], request * 4 + source["op_id"])] == source["delay_cycles"]


def test_p88_full_chain_conserves_traffic_and_serial_completions() -> None:
    evidence = _evidence()
    assert evidence["request_count"] == 3
    assert evidence["operations_per_core"] == 12
    assert evidence["operation_count"] == 24
    assert evidence["flow_count"] == 24
    assert evidence["packet_count"] == 1920
    assert evidence["noc_leaf_bytes"] == 491520
    assert evidence["dram_total_bytes"] == 393216
    assert evidence["cached_backend_request_count_per_request"] == 4096
    assert evidence["cached_backend_request_count_total"] == 12288
    assert evidence["baseline_cycles"] == 3072
    assert evidence["feedback_cycles"] == 7947
    assert evidence["cycle_change"] == 4875
    assert evidence["isolated_p87_cycles"] == 2649
    assert evidence["chain_vs_isolated_sum_cycles"] == 0
    assert evidence["request_completions"] == [
        {"request_id": 0, "first_start_cycle": 0, "last_finish_cycle": 2649, "operation_count": 8},
        {"request_id": 1, "first_start_cycle": 2649, "last_finish_cycle": 5298, "operation_count": 8},
        {"request_id": 2, "first_start_cycle": 5298, "last_finish_cycle": 7947, "operation_count": 8},
    ]


def test_p88_runner_replays_evidence_and_delay_manifests_exactly() -> None:
    evidence = _evidence()
    assert hashlib.sha256(P87.read_bytes()).hexdigest() == evidence["input_sha256"]["P87"]
    graph = _graph()
    noc = _replicate_delays(json.loads(P87.read_text(encoding="utf-8"))["fixed_point_noc_delays"])
    dram = _replicate_delays(json.loads(P87.read_text(encoding="utf-8"))["fixed_point_dram_delays"])
    event = _schedule(graph, noc, dram)
    assert event["makespan_cycles_per_gdn_layer"] == evidence["feedback_cycles"]
    assert event["noc_completion_latency_by_core_op"] == evidence["replicated_noc_delays"]
    assert event["external_completion_latency_by_core_op"] == evidence["replicated_dram_delays"]
    assert len(_export_flows(graph, event)) == 24
    assert _request_completions(event) == evidence["request_completions"]
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert evidence["feedback_event"][key] == evidence["baseline_event"][key]


def test_p88_scope_does_not_claim_backend_or_production_service_closure() -> None:
    evidence = _evidence()
    assert "no new BookSim2 or Ramulator2 run" in evidence["scope"]["backend"]
    assert "not regenerated" in evidence["limitations"][0]
    assert "without overlapping arrivals" in evidence["limitations"][1]
    text = REPORT.read_text(encoding="utf-8")
    assert "顺序多请求调度重放" in text
    assert "不是三请求联合后端仿真" in text
    assert "没有在本轮重新执行" in text
    assert "不产生生产Qwen" in text
