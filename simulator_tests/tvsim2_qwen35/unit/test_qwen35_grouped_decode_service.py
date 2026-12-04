from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_grouped_decode_service import (
    DecodeReadyRequest,
    GroupCost,
    GroupedDecodeScheduler,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_service/qwen35_grouped_decode_service_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p96_Qwen35_小并发边缘异步组批等待_20261204.md"


def _costs() -> dict[int, GroupCost]:
    return {
        1: GroupCost(100, 1000, 100, 1.0),
        2: GroupCost(180, 1000, 200, 1.5),
        4: GroupCost(260, 1000, 400, 2.0),
    }


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P96 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p96_simultaneous_requests_form_full_g4_without_wait() -> None:
    requests = [DecodeReadyRequest(f"r{index}", 0) for index in range(4)]
    result = GroupedDecodeScheduler(
        requests, _costs(), max_group_size=4, formation_timeout_cycles=0
    ).run()
    assert len(result["events"]) == 1
    assert result["events"][0]["group_size"] == 4
    assert result["events"][0]["start_cycle"] == 0
    assert result["makespan_cycles"] == 260
    assert result["output_tokens"] == 32
    assert result["dram_weight_bytes"] == 1000
    assert result["dram_private_bytes"] == 400


def test_p96_timeout_and_busy_queue_form_only_audited_partial_groups() -> None:
    requests = [DecodeReadyRequest(f"r{index}", 10 * index) for index in range(4)]
    result = GroupedDecodeScheduler(
        requests, _costs(), max_group_size=4, formation_timeout_cycles=5
    ).run()
    assert [event["group_size"] for event in result["events"]] == [1, 2, 1]
    assert [event["start_cycle"] for event in result["events"]] == [5, 105, 285]
    assert result["makespan_cycles"] == 385
    assert result["group_formation_idle_cycles"] == 5
    assert all(event["start_cycle"] >= max(event["ready_cycles"]) for event in result["events"])
    assert sum(event["request_ids"].count("r3") for event in result["events"]) == 1


def test_p96_zero_timeout_can_group_requests_queued_during_busy_step() -> None:
    requests = [DecodeReadyRequest("r0", 0), DecodeReadyRequest("r1", 10)]
    result = GroupedDecodeScheduler(
        requests, _costs(), max_group_size=2, formation_timeout_cycles=0
    ).run()
    assert [event["group_size"] for event in result["events"]] == [1, 1]
    simultaneous = [DecodeReadyRequest("r0", 0), DecodeReadyRequest("r1", 0)]
    grouped = GroupedDecodeScheduler(
        simultaneous, _costs(), max_group_size=2, formation_timeout_cycles=0
    ).run()
    assert [event["group_size"] for event in grouped["events"]] == [2]


def test_p96_evidence_conserves_requests_private_traffic_and_resource_time() -> None:
    evidence = _evidence()
    assert len(evidence["trace"]) == 4
    assert len(evidence["results"]) == 6
    first_cost = evidence["group_costs"]["1"]
    for row in evidence["results"]:
        assert len(row["requests"]) == 4
        assert sorted(request["request_id"] for request in row["requests"]) == ["r0", "r1", "r2", "r3"]
        assert row["output_tokens"] == 32
        assert row["dram_private_bytes"] == 4 * first_cost["dram_private_bytes"]
        assert row["dram_weight_bytes"] == row["group_count"] * first_cost["dram_weight_bytes"]
        assert row["d_busy_cycles"] + row["d_idle_cycles"] == pytest.approx(row["makespan_cycles"])
        assert row["dynamic_energy_j"] == pytest.approx(sum(event["dynamic_energy_j"] for event in row["events"]))
        for first, second in zip(row["events"], row["events"][1:]):
            assert first["end_cycle"] <= second["start_cycle"] + 1e-9
        assert all(event["start_cycle"] >= max(event["ready_cycles"]) for event in row["events"])


def test_p96_scope_separates_single_step_service_from_full_qos() -> None:
    evidence = _evidence()
    assert "not a measured arrival trace" in evidence["scope"]["trace_assumption"]
    assert "P-side utilization" in evidence["scope"]["not_covered"]
    assert "TPOT" in evidence["scope"]["not_covered"]
    assert "D phase utilization is busy time" in evidence["limitations"][2]
    text = REPORT.read_text(encoding="utf-8")
    assert "不是TTFT或TPOT" in text
    assert "不能据此直接选定最终G" in text
    assert "P97" in text
