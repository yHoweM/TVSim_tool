from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_arrival_sensitivity/qwen35_grouped_arrival_sensitivity_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p99_Qwen35_分组完整服务到达间隔敏感性_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P99 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p99_complete_service_matrix_and_original_reproduction() -> None:
    evidence = _evidence()
    assert len(evidence["scenarios"]) == 6
    assert evidence["summary"]["total_complete_service_runs"] == 36
    assert evidence["original_g1_reproduction"]["makespan_cycle_delta_vs_p98"] == 0
    assert evidence["original_g1_reproduction"]["request_completion_cycles_equal"] is True
    for scenario in evidence["scenarios"]:
        assert len(scenario["trace"]) == 4
        assert len(scenario["results"]) == 6
        for row in scenario["results"]:
            assert row["cached_decode_steps"] == 1020
            assert row["output_tokens"] == 8192
            assert sum(row["decode_group_histogram"].values()) == row["decode_group_count"]


def test_p99_dense_arrivals_form_real_g2_and_g2_nowait_wins() -> None:
    evidence = _evidence()
    assert evidence["summary"]["patterns_with_actual_grouping"] == ["co_arrival", "gap_p4_025", "gap_p4_100"]
    for scenario in evidence["scenarios"][:3]:
        summary = scenario["summary"]
        assert summary["highest_throughput_configuration"] == "g2_nowait"
        assert summary["lowest_energy_per_token_configuration"] == "g2_nowait"
        assert summary["lowest_average_tpot_configuration"] == "g2_nowait"
        g2 = scenario["results"][1]
        assert g2["configuration"] == "g2_nowait"
        assert g2["decode_group_histogram"] == {"g1": 512, "g2": 254, "g4": 0}
        assert g2["grouped_request_assignments"] == 508
        assert g2["average_decode_group_size"] == pytest.approx(1020 / 766)
        comparison = g2["comparison_vs_same_trace_g1"]
        assert comparison["throughput_increase_percent"] == pytest.approx(26.168506332322615)
        assert comparison["average_tpot_change_percent"] == pytest.approx(-21.4017020009587)
        assert comparison["energy_per_token_reduction_percent"] == pytest.approx(16.87888045253362)


def test_p99_sparse_arrivals_preserve_no_grouping_negative_result() -> None:
    evidence = _evidence()
    for scenario in evidence["scenarios"][3:]:
        assert scenario["summary"]["configurations_with_grouping"] == []
        assert scenario["summary"]["max_average_group_size"] == 1
        for row in scenario["results"]:
            assert row["decode_group_histogram"] == {"g1": 1020, "g2": 0, "g4": 0}
    assert evidence["summary"]["total_g4_events"] == 0


def test_p99_scope_does_not_claim_variable_history_or_measured_arrivals() -> None:
    evidence = _evidence()
    assert "not measured vehicle" in evidence["limitations"][0]
    assert "variable-history continuous batching" in evidence["limitations"][2]
    assert "P98 retains the full baseline events" in evidence["limitations"][3]
    text = REPORT.read_text(encoding="utf-8")
    assert "分界位于1至1.5倍Prefill间隔之间" in text
    assert "不是实测应用trace" in text
    assert "P100" in text
