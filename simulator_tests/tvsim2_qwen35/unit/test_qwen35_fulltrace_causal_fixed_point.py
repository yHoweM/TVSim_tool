from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_causal_fixed_point import (
    _export_flows,
    _graph,
    _schedule,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/qwen35_fulltrace_causal_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p87_Qwen35_完整Trace方向因果联合闭环_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P87 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p87_every_iteration_covers_full_trace_and_backend_hashes() -> None:
    evidence = _evidence()
    iterations = evidence["iterations"]
    assert len(iterations) >= 2
    assert iterations[-1]["fixed_point"] is True
    assert all(not row["fixed_point"] for row in iterations[:-1])
    assert iterations[-1]["input_noc_delays"] == iterations[-1]["updated_noc_delays"]
    assert iterations[-1]["input_dram_delays"] == iterations[-1]["updated_dram_delays"]
    for row in iterations:
        assert row["flow_count"] == len(row["flows"]) == len(row["flow_results"]) == 8
        assert row["packet_count"] == 640
        assert row["dram_request_count"] == 4096
        assert row["noc_leaf_bytes"] == 163840
        assert row["dram_total_bytes"] == 131072
        assert row["operation_count"] == 8
        assert row["booksim"]["accepted_packets_derived"] == 640
        for stage, requests in (("read_dram", 3072), ("write_dram", 1024)):
            dram = row[stage]
            assert dram["request_count"] == requests
            for key in ("request", "completion"):
                path = ROOT / dram[f"{key}_file"]
                assert hashlib.sha256(path.read_bytes()).hexdigest() == dram[f"{key}_sha256"]
                assert len(path.read_text(encoding="utf-8").splitlines()) == requests
        noc_completion = ROOT / row["booksim"]["completion_file"]
        assert hashlib.sha256(noc_completion.read_bytes()).hexdigest() == row["booksim"]["completion_sha256"]


def test_p87_read_and_write_dependencies_have_correct_direction() -> None:
    evidence = _evidence()
    for row in evidence["iterations"]:
        writes = {item["flow_id"]: item for item in row["write_dram"]["flows"]}
        shared_dram_completions = set()
        for flow in row["flow_results"]:
            if flow["flow_type"] == "dram_read":
                assert flow["noc_scheduled_start_cycle"] == flow["dram_completion_cycle"]
                assert flow["dependency"] == "event start -> whole DRAM read -> whole NoC delivery"
                if flow["op_id"] == 1:
                    shared_dram_completions.add(flow["dram_completion_cycle"])
            else:
                write = writes[flow["flow_id"]]
                assert write["stage_start_cycle"] == flow["noc_completion_cycle"]
                assert write["first_issue_cycle"] >= flow["noc_completion_cycle"]
                assert flow["dependency"] == "event start -> whole NoC delivery -> whole DRAM write"
            assert flow["noc_first_injection_cycle"] >= flow["noc_scheduled_start_cycle"]
        assert len(shared_dram_completions) == 1


def test_p87_feedback_components_reproduce_causal_completion_exactly() -> None:
    evidence = _evidence()
    for row in evidence["iterations"]:
        for flow in row["flow_results"]:
            assert flow["causal_final_completion_cycle"] == (
                flow["event_ideal_finish_cycle"]
                + flow["updated_noc_component_cycles"]
                + flow["updated_dram_component_cycles"]
            )
            assert flow["updated_noc_component_cycles"] >= 0
            assert flow["updated_dram_component_cycles"] >= 0
            if flow["flow_type"] == "dram_read":
                assert flow["updated_dram_component_cycles"] == (
                    flow["dram_completion_cycle"] - flow["event_start_cycle"]
                )
                assert flow["updated_noc_component_cycles"] == (
                    flow["noc_completion_cycle"] - flow["dram_completion_cycle"]
                    - (flow["event_ideal_finish_cycle"] - flow["event_start_cycle"])
                )
            else:
                assert flow["updated_noc_component_cycles"] == (
                    flow["noc_completion_cycle"] - flow["event_start_cycle"]
                )
                assert flow["updated_dram_component_cycles"] == (
                    flow["causal_final_completion_cycle"] - flow["noc_completion_cycle"]
                    - (flow["event_ideal_finish_cycle"] - flow["event_start_cycle"])
                )


def test_p87_fixed_point_replays_and_compares_only_scoped_cycles() -> None:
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
    assert _export_flows(graph, event) == evidence["iterations"][-1]["flows"]
    assert evidence["cycle_change"] == evidence["fixed_point_cycles"] - evidence["baseline_cycles"]
    assert evidence["cycle_change_vs_p86"] == (
        evidence["fixed_point_cycles"] - evidence["p86_additive_fixed_point_cycles"]
    )
    assert evidence["production_context"]["status"] == "not simulated in P87"


def test_p87_scope_preserves_whole_flow_and_production_limits() -> None:
    evidence = _evidence()
    assert "Whole-flow barriers" in evidence["limitations"][0]
    assert "not beat/request-level coupling" in evidence["scope"]["coverage"]
    text = REPORT.read_text(encoding="utf-8")
    assert "整flow屏障" in text
    assert "不是逐请求或逐拍流水" in text
    assert "不是生产Qwen延迟" in text
    assert "不单独解释为硬件开销" in text
