from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import (
    POLICIES,
    MixedServiceScheduler,
    PhaseCost,
    RequestSpec,
    allocate_dram,
    percentile_nearest_rank,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service import synthetic_trace

ROOT = Path(__file__).resolve().parents[3]
P50 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_mixed_service/qwen35_mixed_service_v1.json"


def _small_service(policy: str) -> dict:
    requests = [
        RequestSpec("r0", 0, 4),
        RequestSpec("r1", 0, 3),
        RequestSpec("r2", 0, 2),
    ]

    def decode_cost(resource: str, history: int) -> PhaseCost:
        del history
        if resource == "P":
            return PhaseCost(cycles=20, dram_bytes=2000, dynamic_energy_j=2)
        return PhaseCost(cycles=300, dram_bytes=24000, dynamic_energy_j=1)

    return MixedServiceScheduler(
        requests,
        policy,
        PhaseCost(cycles=100, dram_bytes=1000, dynamic_energy_j=10),
        decode_cost,
        dram_bytes_per_cycle=128,
        p_static_power_w=1,
        d_static_power_w=0.5,
        frequency_hz=1000,
    ).run()


def _assert_no_resource_overlap(events: list[dict]) -> None:
    for resource in ("P", "D"):
        resource_events = sorted(
            (event for event in events if event["resource"] == resource),
            key=lambda event: event["start_cycle"],
        )
        for first, second in zip(resource_events, resource_events[1:]):
            assert first["end_cycle"] <= second["start_cycle"] + 1e-7


def test_p50_dram_allocation_is_work_conserving_and_bounded() -> None:
    costs = [PhaseCost(100, 10000, 0), PhaseCost(100, 4000, 0)]
    allocation = allocate_dram(costs, 128)
    assert allocation == pytest.approx([88, 40])
    assert sum(allocation) == pytest.approx(128)
    assert allocate_dram(costs, 200) == pytest.approx([100, 40])
    assert allocate_dram([], 128) == []
    assert percentile_nearest_rank([4, 1, 3, 2], 0.95) == 4


@pytest.mark.parametrize("policy", POLICIES)
def test_p50_token_conservation_history_progress_and_resource_exclusion(policy: str) -> None:
    result = _small_service(policy)
    assert len(result["events"]) == 9
    assert result["cached_decode_steps"] == 6
    assert result["output_tokens"] == 8 * (4 + 3 + 2)
    by_request = defaultdict(list)
    for event in result["events"]:
        by_request[event["request_id"]].append(event)
        assert event["cycles"] >= event["standalone_cycles"] * (1 - 1e-9)
    for request in result["requests"]:
        events = by_request[request["request_id"]]
        prefill = [event for event in events if event["phase"] == "prefill"]
        decode = sorted(
            (event for event in events if event["phase"] == "decode"),
            key=lambda event: event["token_index"],
        )
        assert len(prefill) == 1
        assert len(decode) == request["output_tokens"] - 1
        assert [event["token_index"] for event in decode] == list(range(len(decode)))
        assert [event["history_tokens"] for event in decode] == list(
            range(1024, 1024 + len(decode))
        )
        assert request["final_history_tokens"] == 1024 + len(decode)
        assert request["cached_decode_steps"] == len(decode)
        assert all(event["start_cycle"] >= prefill[0]["end_cycle"] for event in decode)
        for first, second in zip(decode, decode[1:]):
            assert first["end_cycle"] <= second["start_cycle"] + 1e-7
    _assert_no_resource_overlap(result["events"])
    assert result["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9
    assert result["dram_total_bytes"] == pytest.approx(
        sum(event["dram_bytes"] for event in result["events"])
    )
    assert result["dynamic_energy_j"] == pytest.approx(
        sum(event["dynamic_energy_j"] for event in result["events"])
    )
    assert result["energy_j"] == pytest.approx(
        result["dynamic_energy_j"] + result["static_energy_j"]
    )


def test_p50_policy_roles_and_finite_trace_completion() -> None:
    p_only = _small_service("p_only")
    fixed = _small_service("fixed_pd")
    borrow = _small_service("p_borrow")
    assert all(event["resource"] == "P" for event in p_only["events"])
    assert all(
        event["resource"] == ("P" if event["phase"] == "prefill" else "D")
        for event in fixed["events"]
    )
    assert any(event["phase"] == "decode" and event["resource"] == "P" for event in borrow["events"])
    assert any(event["phase"] == "decode" and event["resource"] == "D" for event in borrow["events"])
    for result in (p_only, fixed, borrow):
        assert all(request["completion_cycle"] is not None for request in result["requests"])


def test_p50_evidence_has_three_complete_policies_and_conserved_events() -> None:
    evidence = json.loads(P50.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_mixed_service.v1"
    assert len(evidence["trace"]) == 4
    assert len(evidence["results"]) == 3
    for result in evidence["results"]:
        assert len(result["events"]) == 2048
        assert result["cached_decode_steps"] == 2044
        assert result["output_tokens"] == 16384
        assert result["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9
        assert result["energy_j"] == pytest.approx(
            result["dynamic_energy_j"] + result["static_energy_j"]
        )
        assert result["p_busy_cycles"] + result["p_idle_cycles"] == pytest.approx(
            result["makespan_cycles"]
        )
        assert result["d_busy_cycles"] + result["d_idle_cycles"] == pytest.approx(
            result["makespan_cycles"]
        )
        _assert_no_resource_overlap(result["events"])


def test_p50_single_request_replay_matches_p49_cycles_and_energy() -> None:
    evidence = json.loads(P50.read_text(encoding="utf-8"))
    assert len(evidence["single_request_validation"]) == 3
    for row in evidence["single_request_validation"]:
        assert abs(row["cycle_error_percent"]) < 1e-9
        assert abs(row["energy_error_percent"]) < 1e-9


def test_p50_summary_and_same_hardware_comparisons_match_rows() -> None:
    evidence = json.loads(P50.read_text(encoding="utf-8"))
    rows = evidence["results"]
    baseline = next(row for row in rows if row["policy"] == "p_only")
    summary = evidence["summary"]
    assert summary["highest_throughput_policy"] == max(
        rows, key=lambda row: row["aggregate_output_tokens_per_second"]
    )["policy"]
    assert summary["lowest_energy_policy"] == min(rows, key=lambda row: row["energy_j"])["policy"]
    for row in rows:
        comparison = row["comparison_vs_same_hardware_p_only"]
        assert comparison["energy_reduction_percent"] == pytest.approx(
            100 * (1 - row["energy_j"] / baseline["energy_j"])
        )
        assert comparison["throughput_increase_percent"] == pytest.approx(
            100 * (
                row["aggregate_output_tokens_per_second"]
                / baseline["aggregate_output_tokens_per_second"] - 1
            )
        )
