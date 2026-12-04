from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.fulltrace_causal_replay import _physical_flows
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_joint_fixed_point import _schedule
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import _export_flows
from model_validation.runners.tvsim2_qwen35.run_qwen35_service_chain_replay import (
    _graph,
    _request_completions,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_causal_replay/qwen35_service_chain_causal_replay_v1.json"
P88 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_replay/qwen35_service_chain_replay_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p89_Qwen35_三请求真实因果后端重放_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P89 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p89_physical_flows_deduplicate_broadcast_per_request_only() -> None:
    graph = _graph()
    event = _schedule(graph, {}, {})
    flows = _export_flows(graph, event)
    physical = _physical_flows(graph, flows)
    assert len(flows) == 24
    assert len(physical) == 21
    noc_shared = [flow for flow in flows if flow["op_id"] % 4 == 1]
    physical_shared = [flow for flow in physical if flow["op_id"] % 4 == 1]
    assert len(noc_shared) == 6
    assert len(physical_shared) == 3
    assert {flow["op_id"] for flow in physical_shared} == {1, 5, 9}
    assert sum(flow["bytes"] for flow in physical) == event["dram_total_bytes"] == 393216


def test_p89_every_iteration_runs_all_three_request_backend_traces() -> None:
    evidence = _evidence()
    iterations = evidence["iterations"]
    assert len(iterations) >= 2
    assert iterations[-1]["fixed_point"] is True
    assert all(not row["fixed_point"] for row in iterations[:-1])
    assert iterations[-1]["input_noc_delays"] == iterations[-1]["updated_noc_delays"]
    assert iterations[-1]["input_dram_delays"] == iterations[-1]["updated_dram_delays"]
    for row in iterations:
        assert row["flow_count"] == len(row["flows"]) == len(row["flow_results"]) == 24
        assert row["packet_count"] == 1920
        assert row["dram_physical_flow_count"] == 21
        assert row["dram_request_count"] == 12288
        assert row["read_dram"]["request_count"] == 9216
        assert row["write_dram"]["request_count"] == 3072
        assert row["noc_leaf_bytes"] == 491520
        assert row["dram_total_bytes"] == 393216
        assert row["operation_count"] == 24
        assert row["booksim"]["accepted_packets_derived"] == 1920
        for stage, requests in (("read_dram", 9216), ("write_dram", 3072)):
            for key in ("request", "completion"):
                path = ROOT / row[stage][f"{key}_file"]
                assert hashlib.sha256(path.read_bytes()).hexdigest() == row[stage][f"{key}_sha256"]
                assert len(path.read_text(encoding="utf-8").splitlines()) == requests
        noc_path = ROOT / row["booksim"]["completion_file"]
        assert hashlib.sha256(noc_path.read_bytes()).hexdigest() == row["booksim"]["completion_sha256"]


def test_p89_all_flows_keep_causal_direction_and_completion_identity() -> None:
    evidence = _evidence()
    for row in evidence["iterations"]:
        writes = {item["flow_id"]: item for item in row["write_dram"]["flows"]}
        shared_by_request = {}
        for flow in row["flow_results"]:
            assert flow["noc_first_injection_cycle"] >= flow["noc_scheduled_start_cycle"]
            assert flow["causal_final_completion_cycle"] == (
                flow["event_ideal_finish_cycle"]
                + flow["updated_noc_component_cycles"]
                + flow["updated_dram_component_cycles"]
            )
            if flow["flow_type"] == "dram_read":
                assert flow["noc_scheduled_start_cycle"] == flow["dram_completion_cycle"]
                if flow["op_id"] % 4 == 1:
                    shared_by_request.setdefault(flow["op_id"], set()).add(flow["dram_completion_cycle"])
            else:
                write = writes[flow["flow_id"]]
                assert write["stage_start_cycle"] == flow["noc_completion_cycle"]
                assert write["first_issue_cycle"] >= flow["noc_completion_cycle"]
        assert len(shared_by_request) == 3
        assert all(len(completions) == 1 for completions in shared_by_request.values())


def test_p89_fixed_point_replays_and_compares_with_p88_cache() -> None:
    evidence = _evidence()
    p88 = json.loads(P88.read_text(encoding="utf-8"))
    assert evidence["fixed_point_event_replay_verified"] is True
    noc = {
        (row["core"], row["op_id"]): row["delay_cycles"]
        for row in evidence["fixed_point_noc_delays"]
    }
    dram = {
        (row["core"], row["op_id"]): row["delay_cycles"]
        for row in evidence["fixed_point_dram_delays"]
    }
    graph = _graph()
    event = _schedule(graph, noc, dram)
    assert event["makespan_cycles_per_gdn_layer"] == evidence["fixed_point_cycles"]
    assert _request_completions(event) == evidence["request_completions"]
    assert evidence["actual_vs_cached_cycles"] == evidence["fixed_point_cycles"] - p88["feedback_cycles"]
    assert evidence["cached_replay_equivalent"] == (
        evidence["actual_vs_cached_cycles"] == 0
        and evidence["request_completions"] == p88["request_completions"]
    )
    assert evidence["actual_vs_cached_cycles"] == -136
    assert evidence["cached_replay_equivalent"] is False
    assert evidence["request_completions"] == [
        {"request_id": 0, "first_start_cycle": 0, "last_finish_cycle": 2649, "operation_count": 8},
        {"request_id": 1, "first_start_cycle": 2649, "last_finish_cycle": 5134, "operation_count": 8},
        {"request_id": 2, "first_start_cycle": 5134, "last_finish_cycle": 7811, "operation_count": 8},
    ]
    assert hashlib.sha256(P88.read_bytes()).hexdigest() == evidence["input_sha256"]["P88"]


def test_p89_scope_does_not_claim_overlapping_or_production_service() -> None:
    evidence = _evidence()
    assert "never across requests" in evidence["scope"]["broadcast"]
    assert "without overlapping arrivals" in evidence["scope"]["dependency"]
    assert "Whole-flow barriers" in evidence["limitations"][1]
    text = REPORT.read_text(encoding="utf-8")
    assert "不跨请求共享" in text
    assert "无重叠到达" in text
    assert "不等于逐请求或逐拍流水" in text
    assert "不产生生产Qwen" in text
