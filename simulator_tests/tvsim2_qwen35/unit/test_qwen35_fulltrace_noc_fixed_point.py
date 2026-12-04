from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import (
    _export_flows,
    _graph,
    _schedule,
    _updated_delays,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_noc_fixed_point/qwen35_fulltrace_noc_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p85_Qwen35_完整TraceNoC迭代闭环_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P85 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p85_reduced_graph_covers_all_external_flows() -> None:
    graph = _graph()
    event = _schedule(graph, {})
    flows = _export_flows(graph, event)
    assert len(graph) == 4
    assert event["makespan_cycles_per_gdn_layer"] == 1024
    assert event["operation_count"] == 8
    assert len(flows) == 8
    assert sum(flow["packet_count_256B"] for flow in flows) == 640
    assert sum(flow["bytes"] for flow in flows) == event["noc_leaf_bytes"] == 163840
    assert sum(flow["op_name"] == "Stage1_SharedWeight" for flow in flows) == 2
    assert {flow["flow_type"] for flow in flows} == {"dram_read", "dram_write"}
    assert event["dram_weight_bytes"] == 32768
    assert event["dram_read_bytes"] == 98304
    assert event["dram_write_bytes"] == 32768
    assert event["dram_total_bytes"] == 131072


def test_p85_delay_update_replaces_old_value_and_keeps_source_backpressure() -> None:
    flow = {
        "flow_id": "f00000000", "core": 0, "op_id": 0,
        "flow_type": "dram_read", "packet_count_256B": 4,
        "start_cycle": 10, "finish_cycle": 55, "leaf_occupancy_cycles": 20,
    }
    completions = {0: {
        "expected_packets": 4, "accepted_packets": 4,
        "first_injection_cycle": 12, "completion_cycle": 75,
    }}
    updated, rows = _updated_delays([flow], completions, {(0, 0): 25})
    assert updated == {(0, 0): 45}
    assert rows[0]["previous_extra_delay_cycles"] == 25
    assert rows[0]["booksim_first_injection_cycle"] == 12
    assert rows[0]["updated_extra_delay_cycles"] == 45


def test_p85_every_iteration_runs_the_complete_trace_and_conserves_packets() -> None:
    evidence = _evidence()
    iterations = evidence["iterations"]
    assert len(iterations) == 4
    assert [row["fixed_point"] for row in iterations] == [False, False, False, True]
    assert iterations[-1]["input_delays"] == iterations[-1]["updated_delays"]
    for row in iterations:
        assert row["flow_count"] == len(row["flows"]) == len(row["flow_results"]) == 8
        assert row["packet_count"] == 640
        assert row["operation_count"] == 8
        assert row["noc_leaf_bytes"] == 163840
        assert row["dram_total_bytes"] == 131072
        booksim = row["booksim"]
        assert booksim["flow_count"] == 8
        assert booksim["scheduled_packets"] == 640
        assert booksim["injected_packets_derived"] == 640
        assert booksim["accepted_packets_derived"] == 640
        trace_path = ROOT / booksim["trace_file"]
        assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == booksim["trace_sha256"]
        assert len(trace_path.read_text(encoding="utf-8").splitlines()) == 8
        completion_path = ROOT / booksim["completion_file"]
        assert hashlib.sha256(completion_path.read_bytes()).hexdigest() == booksim["completion_sha256"]
        assert len(completion_path.read_text(encoding="utf-8").splitlines()) == 9
        for flow in row["flow_results"]:
            assert flow["booksim_first_injection_cycle"] >= flow["start_cycle"]


def test_p85_fixed_point_replays_identical_event_timing() -> None:
    evidence = _evidence()
    assert evidence["fixed_point_event_replay_verified"] is True
    delays = {
        (row["core"], row["op_id"]): row["delay_cycles"]
        for row in evidence["fixed_point_delays"]
    }
    graph = _graph()
    event = _schedule(graph, delays)
    flows = _export_flows(graph, event)
    assert event["makespan_cycles_per_gdn_layer"] == evidence["fixed_point_cycles"] == 1191
    assert evidence["baseline_cycles"] == 1024
    assert evidence["cycle_change"] == 167
    assert flows == evidence["iterations"][-1]["flows"]
    assert event["noc_completion_latency_by_core_op"] == evidence["fixed_point_delays"]


def test_p85_scope_does_not_claim_production_or_dram_closure() -> None:
    evidence = _evidence()
    assert evidence["production_context"]["flow_count"] == 94240
    assert evidence["production_context"]["packet_count"] == 223901184
    assert evidence["production_context"]["status"] == "not simulated in P85"
    assert "not the production Qwen3.5-9B trace" in evidence["scope"]["coverage"]
    assert "Ramulator2" in evidence["limitations"][1]
    text = REPORT.read_text(encoding="utf-8")
    assert "缩小依赖图的全trace NoC闭环" in text
    assert "不是生产Qwen延迟" in text
    assert "Ramulator2" in text
