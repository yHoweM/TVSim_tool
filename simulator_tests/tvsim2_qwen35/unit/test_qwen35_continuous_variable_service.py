from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_continuous_variable_service/qwen35_continuous_variable_service_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p106_Qwen35_连续可变History完整服务_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P106 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p106_reproduces_p103_and_continuous_event_conservation() -> None:
    evidence = _evidence()
    for reproduction in evidence["p103_reproduction"].values():
        assert reproduction["makespan_cycle_delta_vs_p103"] == 0
        assert reproduction["energy_delta_j_vs_p103"] == 0
        assert reproduction["request_completion_cycles_equal_to_p103"] is True
    baseline, single, continuous = evidence["results"]
    assert baseline["decode_group_count"] == 510
    assert single["decode_group_count"] == 509
    assert continuous["decode_group_count"] == 257
    assert continuous["cached_decode_steps"] == 510
    assert continuous["output_tokens"] == 4096
    assert continuous["average_decode_group_size"] == pytest.approx(510 / 257)
    assert all(request["final_history_tokens"] == 1279 for request in continuous["requests"])
    grouped = [event for event in continuous["events"] if event["phase"] == "decode" and event["group_size"] == 2]
    assert len(grouped) == 253
    for event in grouped:
        assert event["padded_macs"] == sum(
            independent_dtree_macs(8, history)["total"] for history in event["request_histories"]
        )
        assert event["history_tokens"] == max(event["request_histories"])
    assert continuous["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9


def test_p106_history_pair_coverage_distinguishes_real_anchor_from_proxy() -> None:
    evidence = _evidence()
    coverage = evidence["history_pair_coverage"]
    assert coverage["g2_events"] == 253
    assert coverage["g1_events"] == 4
    assert coverage["unique_history_pairs"] == 253
    assert coverage["max_history_delta"] == 2
    assert coverage["all_pairs_within_p104_history_envelope"] is True
    assert coverage["all_pairs_within_p104_delta_envelope"] is True
    assert coverage["event_count_by_cost_evidence_source"] == {
        "P100-P104 real variable anchor available; proxy still used": 1,
        "max-only proxy only": 252,
    }
    for index, row in enumerate(coverage["pairs"]):
        assert row["request_histories"] == [1024 + index, 1026 + index]
        assert row["event_count"] == 1
        assert row["first_token_indices"] == [index, index + 2]
    assert "not per-pair event validation" in coverage["meaning"]


def test_p106_service_comparisons_and_utilization_identities() -> None:
    evidence = _evidence()
    baseline, single, continuous = evidence["results"]
    comparison = continuous["comparison_vs_g1"]
    assert comparison["throughput_increase_percent"] == pytest.approx(
        100 * (continuous["aggregate_output_tokens_per_second"] / baseline["aggregate_output_tokens_per_second"] - 1)
    )
    assert comparison["average_tpot_change_percent"] == pytest.approx(
        100 * (continuous["average_tpot_cycles"] / baseline["average_tpot_cycles"] - 1)
    )
    assert comparison["energy_per_token_reduction_percent"] == pytest.approx(
        100 * (1 - continuous["energy_per_output_token_j"] / baseline["energy_per_output_token_j"])
    )
    assert comparison["dram_reduction_percent"] == pytest.approx(
        100 * (1 - continuous["dram_total_bytes"] / baseline["dram_total_bytes"])
    )
    assert comparison["p95_ttft_change_percent"] == 0
    assert continuous["p_phase_utilization"] + continuous["p_idle_cycles"] / continuous["makespan_cycles"] == pytest.approx(1)
    assert continuous["d_phase_utilization"] + continuous["d_idle_cycles"] / continuous["makespan_cycles"] == pytest.approx(1)
    assert continuous["comparison_vs_single_anchor"]["throughput_increase_percent"] == pytest.approx(
        100 * (continuous["aggregate_output_tokens_per_second"] / single["aggregate_output_tokens_per_second"] - 1)
    )


def test_p106_scope_does_not_claim_full_event_or_thermal_closure() -> None:
    evidence = _evidence()
    assert "no per-pair full-event replay" in evidence["scope"]["cost_model"]
    assert "thermal feedback" in evidence["scope"]["not_covered"]
    assert "not a sequence of per-pair full-event replays" in evidence["limitations"][0]
    assert "No thermal feedback is applied" in evidence["limitations"][3]
    text = REPORT.read_text(encoding="utf-8")
    assert "包络覆盖不等于逐对真实事件验证" in text
    assert "未接入热反馈" in text
