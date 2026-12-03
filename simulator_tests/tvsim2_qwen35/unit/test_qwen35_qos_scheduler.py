from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import (
    MixedServiceScheduler,
    PhaseCost,
    RequestSpec,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler import (
    POLICY_CONFIGS,
    TPOT_LIMIT,
    TTFT_LIMIT,
)

ROOT = Path(__file__).resolve().parents[3]
P52 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_qos_scheduler/qwen35_qos_scheduler_v1.json"


def _qos_service(dram_policy: str, guard: int | None = None) -> dict:
    def decode_cost(resource: str, history: int) -> PhaseCost:
        del resource, history
        return PhaseCost(cycles=300, dram_bytes=30000, dynamic_energy_j=1)

    return MixedServiceScheduler(
        [RequestSpec("r0_l256", 0, 256), RequestSpec("r1_l1024", 0, 1024)],
        "p_borrow",
        PhaseCost(cycles=100, dram_bytes=10000, dynamic_energy_j=10),
        decode_cost,
        dram_bytes_per_cycle=128,
        dram_policy=dram_policy,
        borrow_max_output_tokens=guard,
        frequency_hz=1000,
    ).run()


def test_p52_prefill_priority_preserves_standalone_prefill_cycles() -> None:
    prioritized = _qos_service("prefill_priority", guard=512)
    prefill_events = [event for event in prioritized["events"] if event["phase"] == "prefill"]
    assert len(prefill_events) == 2
    assert all(event["cycles"] == pytest.approx(event["standalone_cycles"]) for event in prefill_events)
    assert prioritized["dram_policy"] == "prefill_priority"
    assert prioritized["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9


def test_p52_lout_guard_limits_only_p_decode_and_default_is_compatible() -> None:
    guarded = _qos_service("fair", guard=512)
    p_decode = [
        event for event in guarded["events"]
        if event["phase"] == "decode" and event["resource"] == "P"
    ]
    assert p_decode
    assert {event["request_id"] for event in p_decode} == {"r0_l256"}
    assert any(
        event["request_id"] == "r1_l1024" and event["resource"] == "D"
        for event in guarded["events"]
    )
    assert guarded["borrow_max_output_tokens"] == 512
    unguarded = _qos_service("fair")
    assert unguarded["dram_policy"] == "fair"
    assert unguarded["borrow_max_output_tokens"] is None


def test_p52_evidence_has_three_scenarios_and_seven_configurations() -> None:
    evidence = json.loads(P52.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_qos_scheduler.v1"
    assert len(evidence["scenarios"]) == 3
    expected_names = {config["name"] for config in POLICY_CONFIGS}
    for scenario in evidence["scenarios"]:
        assert len(scenario["trace"]) == 4
        assert len(scenario["results"]) == len(POLICY_CONFIGS) == 7
        assert {row["configuration"] for row in scenario["results"]} == expected_names
        for row in scenario["results"]:
            assert "events" not in row
            assert row["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9
            assert row["qos"]["ttft_limit"] == TTFT_LIMIT
            assert row["qos"]["tpot_limit"] == TPOT_LIMIT


def test_p52_qos_ratios_feasibility_and_selections_match_rows() -> None:
    evidence = json.loads(P52.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        rows = scenario["results"]
        baseline = next(row for row in rows if row["configuration"] == "p_only_fair")
        feasible = []
        for row in rows:
            qos = row["qos"]
            assert qos["p95_ttft_ratio_vs_p_only"] == pytest.approx(
                row["p95_ttft_cycles"] / baseline["p95_ttft_cycles"]
            )
            assert qos["p95_tpot_ratio_vs_p_only"] == pytest.approx(
                row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"]
            )
            expected = (
                qos["p95_ttft_ratio_vs_p_only"] <= TTFT_LIMIT
                and qos["p95_tpot_ratio_vs_p_only"] <= TPOT_LIMIT
            )
            assert qos["feasible"] == expected
            if expected:
                feasible.append(row)
        selection = scenario["selection"]
        assert selection["feasible_configurations"] == [row["configuration"] for row in feasible]
        if feasible:
            assert selection["lowest_energy_per_token"] == min(
                feasible, key=lambda row: row["energy_per_output_token_j"]
            )["configuration"]
            assert selection["highest_throughput"] == max(
                feasible, key=lambda row: row["aggregate_output_tokens_per_second"]
            )["configuration"]


def test_p52_summary_feasible_counts_match_scenarios() -> None:
    evidence = json.loads(P52.read_text(encoding="utf-8"))
    scenarios = evidence["scenarios"]
    for name, count in evidence["summary"]["feasible_counts"].items():
        assert count == sum(
            next(row for row in scenario["results"] if row["configuration"] == name)["qos"]["feasible"]
            for scenario in scenarios
        )
