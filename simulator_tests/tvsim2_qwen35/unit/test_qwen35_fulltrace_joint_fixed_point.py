from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_joint_fixed_point import (
    _export_flows,
    _graph,
    _physical_dram_flows,
    _schedule,
    _updated_noc_delays,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback import build_request_trace

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_joint_fixed_point/qwen35_fulltrace_joint_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p86_Qwen35_完整Trace联合加性回灌_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P86 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p86_per_core_external_delay_overrides_shared_fallback() -> None:
    op = {
        "id": 0, "name": "weight", "kind": "input_projection", "engine": "sa",
        "deps": [], "succs": [], "duration": 1, "external": True,
        "external_transfer_kib": 1, "external_direction": "read",
        "weight_consumer_bytes_per_cycle": 128,
    }
    event = schedule_global_gdn(
        [op], core_count=2,
        external_completion_latency_by_op={0: 3},
        external_completion_latency_by_core_op={(0, 0): 5},
    )
    assert [row["completion_cycle"] for row in event["per_core"]] == [13, 11]
    assert event["external_completion_latency_by_core_op"] == [
        {"core": 0, "op_id": 0, "delay_cycles": 5}
    ]
    assert event["external_completion_latency_by_op"] == {0: 3}
    assert event["dram_weight_bytes"] == 1024
    assert event["noc_leaf_bytes"] == 2048


def test_p86_physical_dram_trace_deduplicates_only_broadcast_read() -> None:
    graph = _graph()
    event = _schedule(graph, {}, {})
    flows = _export_flows(graph, event)
    physical = _physical_dram_flows(flows)
    requests = build_request_trace(physical)
    assert len(flows) == 8
    assert len(physical) == 7
    assert sum(flow["op_name"] == "Stage1_SharedWeight" for flow in flows) == 2
    assert sum(flow["op_name"] == "Stage1_SharedWeight" for flow in physical) == 1
    assert sum(flow["bytes"] for flow in physical) == event["dram_total_bytes"] == 131072
    assert len(requests) == 4096
    assert sum(request["size_bytes"] for request in requests) == 131072


def test_p86_noc_update_replaces_only_noc_component() -> None:
    flow = {
        "flow_id": "f00000000", "core": 0, "op_id": 0,
        "packet_count_256B": 4, "start_cycle": 10,
        "finish_cycle": 42, "leaf_occupancy_cycles": 20,
    }
    completions = {0: {
        "expected_packets": 4, "accepted_packets": 4,
        "first_injection_cycle": 12, "completion_cycle": 75,
    }}
    updated, rows = _updated_noc_delays(
        [flow], completions, {(0, 0): 5}, {(0, 0): 7},
    )
    assert updated == {(0, 0): 45}
    assert rows[0]["previous_noc_extra_cycles"] == 5
    assert rows[0]["previous_dram_extra_cycles"] == 7
    assert rows[0]["updated_noc_extra_cycles"] == 45


def test_p86_every_iteration_covers_all_flows_requests_and_hashes() -> None:
    evidence = _evidence()
    iterations = evidence["iterations"]
    assert len(iterations) >= 2
    assert iterations[-1]["fixed_point"] is True
    assert all(not row["fixed_point"] for row in iterations[:-1])
    assert iterations[-1]["input_noc_delays"] == iterations[-1]["updated_noc_delays"]
    assert iterations[-1]["input_dram_delays"] == iterations[-1]["updated_dram_delays"]
    for row in iterations:
        assert row["flow_count"] == len(row["flows"]) == len(row["noc_flow_results"]) == 8
        assert row["packet_count"] == 640
        assert row["dram_request_count"] == 4096
        assert row["noc_leaf_bytes"] == 163840
        assert row["dram_total_bytes"] == 131072
        assert row["operation_count"] == 8
        booksim = row["booksim"]
        assert booksim["scheduled_packets"] == booksim["injected_packets_derived"] == 640
        assert booksim["accepted_packets_derived"] == 640
        dram = row["dram"]
        assert dram["physical_flow_count"] == 7
        assert dram["noc_flow_count"] == 8
        assert dram["broadcast_dram_reads_deduplicated"] == 1
        assert dram["request_bytes"] == 131072
        for key in ("request", "completion"):
            path = ROOT / dram[f"{key}_file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == dram[f"{key}_sha256"]
            assert len(path.read_text(encoding="utf-8").splitlines()) == 4096
        noc_completion = ROOT / booksim["completion_file"]
        assert hashlib.sha256(noc_completion.read_bytes()).hexdigest() == booksim["completion_sha256"]


def test_p86_fixed_point_replays_and_preserves_scope() -> None:
    evidence = _evidence()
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
    assert evidence["cycle_change"] == evidence["fixed_point_cycles"] - evidence["baseline_cycles"]
    assert _export_flows(graph, event) == evidence["iterations"][-1]["flows"]
    assert event["noc_completion_latency_by_core_op"] == evidence["fixed_point_noc_delays"]
    assert event["external_completion_latency_by_core_op"] == evidence["fixed_point_dram_delays"]
    assert evidence["production_context"]["status"] == "not simulated in P86"
    assert "not request-level simultaneous" in evidence["scope"]["physical_meaning"]
    assert "independently" in evidence["limitations"][1]
    text = REPORT.read_text(encoding="utf-8")
    assert "联合加性反馈" in text
    assert "不是生产Qwen延迟" in text
    assert "尚未建立请求级跨后端反压" in text
