from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_grouped_mixed_service import (
    GroupedMixedServiceScheduler,
    GroupedPhaseCost,
)
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import (
    MixedServiceScheduler,
    PhaseCost,
    RequestSpec,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_mixed_service/qwen35_grouped_mixed_service_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p98_Qwen35_P4D16分组完整Lout256混合服务_20261204.md"


def _grouped_cost(group: int, history: int) -> GroupedPhaseCost:
    return GroupedPhaseCost(
        cycles={1: 300, 2: 500, 4: 800}[group] + history - 1024,
        dram_bytes=group * 24000,
        dynamic_energy_j={1: 1.0, 2: 1.5, 4: 2.0}[group],
        padded_macs=group * 1000,
    )


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P98 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _assert_conservation(result: dict) -> None:
    by_request = defaultdict(list)
    for event in result["events"]:
        if event["phase"] == "decode":
            assert event["history_tokens"] == 1024 + event["token_index"]
            for request_id in event["request_ids"]:
                by_request[request_id].append(event)
    for request in result["requests"]:
        events = sorted(by_request[request["request_id"]], key=lambda event: event["start_cycle"])
        assert len(events) == request["output_tokens"] - 1
        assert [event["token_index"] for event in events] == list(range(len(events)))
        assert request["final_history_tokens"] == 1024 + len(events)
    for resource in ("P", "D"):
        events = sorted(
            (event for event in result["events"] if event["resource"] == resource),
            key=lambda event: event["start_cycle"],
        )
        for first, second in zip(events, events[1:]):
            assert first["end_cycle"] <= second["start_cycle"] + 1e-7
    assert result["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9


def test_p98_g1_exactly_reproduces_unchanged_mixed_scheduler() -> None:
    requests = [RequestSpec("r0", 0, 4), RequestSpec("r1", 30, 3), RequestSpec("r2", 90, 2)]
    prefill = PhaseCost(100, 1000, 10)
    reference = MixedServiceScheduler(
        requests,
        "fixed_pd",
        prefill,
        lambda resource, history: PhaseCost(300 + history - 1024, 24000, 1.0),
        dram_bytes_per_cycle=128,
        dram_policy="prefill_priority",
        p_static_power_w=1,
        d_static_power_w=0.5,
        frequency_hz=1000,
    ).run()
    grouped = GroupedMixedServiceScheduler(
        requests,
        prefill,
        _grouped_cost,
        max_group_size=1,
        formation_timeout_cycles=0,
        p_static_power_w=1,
        d_static_power_w=0.5,
        frequency_hz=1000,
    ).run()
    assert grouped["makespan_cycles"] == pytest.approx(reference["makespan_cycles"])
    assert grouped["average_tpot_cycles"] == pytest.approx(reference["average_tpot_cycles"])
    assert grouped["energy_j"] == pytest.approx(reference["energy_j"])
    assert [row["completion_cycle"] for row in grouped["requests"]] == pytest.approx(
        [row["completion_cycle"] for row in reference["requests"]]
    )


def test_p98_equal_history_groups_join_and_leave_at_token_boundaries() -> None:
    requests = [RequestSpec(f"r{index}", 0, 3) for index in range(4)]
    result = GroupedMixedServiceScheduler(
        requests,
        PhaseCost(100, 1000, 10),
        _grouped_cost,
        max_group_size=2,
        formation_timeout_cycles=0,
        frequency_hz=1000,
    ).run()
    assert any(event["group_size"] == 2 for event in result["events"] if event["phase"] == "decode")
    assert result["average_decode_group_size"] > 1
    assert result["cached_decode_steps"] == 8
    _assert_conservation(result)


def test_p98_evidence_has_complete_lout_and_g1_reproduction() -> None:
    evidence = _evidence()
    assert len(evidence["trace"]) == 4
    assert len(evidence["results"]) == 6
    reproduction = evidence["g1_unchanged_scheduler_reproduction"]
    assert reproduction["makespan_cycle_delta_vs_unchanged_scheduler"] == 0
    assert reproduction["request_completion_cycles_equal"] is True
    assert evidence["summary"]["total_g2_or_g4_events"] == 0
    assert evidence["summary"]["configurations_with_actual_grouping"] == []
    for row in evidence["results"]:
        assert row["average_decode_group_size"] == 1
        assert row["decode_group_count"] == 1020
        assert row["output_tokens"] == 8192
        assert row["cached_decode_steps"] == 1020
        assert row["p_phase_utilization"] + row["p_idle_cycles"] / row["makespan_cycles"] == pytest.approx(1)
        assert row["d_phase_utilization"] + row["d_idle_cycles"] / row["makespan_cycles"] == pytest.approx(1)
        _assert_conservation(row)


def test_p98_scope_separates_phase_and_mac_utilization() -> None:
    evidence = _evidence()
    assert "equal-history" in evidence["scope"]["decode"]
    assert "not a measured vehicle" in evidence["limitations"][0]
    assert "D-tree MAC utilization" in evidence["limitations"][3]
    text = REPORT.read_text(encoding="utf-8")
    assert "不是D-tree MAC利用率" in text
    assert "不是实测车载/机器人/移动端trace" in text
    assert "逐请求完成时刻等价：**True**" in text
