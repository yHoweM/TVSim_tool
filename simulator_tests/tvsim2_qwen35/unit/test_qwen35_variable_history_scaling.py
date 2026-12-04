from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_scaling/qwen35_variable_history_scaling_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p101_Qwen35_可变History差值敏感性_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P101 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p101_new_history_pair_conserves_macs_weights_and_private_traffic() -> None:
    evidence = _evidence()
    result = evidence["new_result"]
    artifact = json.loads((ROOT / result["artifact"]).read_text(encoding="utf-8"))
    assert result["request_histories"] == [1024, 1280]
    expected_macs = sum(independent_dtree_macs(8, history)["total"] for history in (1024, 1280))
    assert result["total_padded_macs"] == expected_macs
    assert artifact["mac_audit"]["graph"]["total_padded"] == expected_macs
    for field, expected in artifact["expected_private_bytes"].items():
        assert artifact["event"][field] == expected
    p95 = json.loads((ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json").read_text(encoding="utf-8"))
    assert result["dram_weight_bytes"] == p95["results"][0]["dram_weight_bytes"]


def test_p101_comparison_covers_existing_and_new_real_events() -> None:
    evidence = _evidence()
    rows = evidence["comparison"]
    assert [row["source"] for row in rows] == ["P95", "P100", "P101 new event", "P97"]
    assert [row["request_histories"] for row in rows] == [[1024, 1024], [1024, 1152], [1024, 1280], [1280, 1280]]
    new = rows[2]
    assert new["cycle_ratio_vs_same_history_g2_max"] <= 1
    assert new["cycle_ratio_vs_same_history_g2_max"] > 0.95
    assert new["cycles"] > rows[0]["cycles"]


def test_p101_serial_speedup_energy_and_traffic_identities() -> None:
    evidence = _evidence()
    result = evidence["new_result"]
    assert result["speedup_vs_serial_g1"] == pytest.approx(result["serial_g1_baseline"]["cycles"] / result["cycles"])
    assert result["dynamic_energy_reduction_vs_serial_g1"] == pytest.approx(
        1 - result["dynamic_energy_j"] / result["serial_g1_baseline"]["dynamic_energy_j"]
    )
    assert result["dram_reduction_vs_serial_g1"] > 0
    assert result["dynamic_energy_reduction_vs_serial_g1"] > 0
    assert result["shared_activation"]["bank_count"] == 8


def test_p101_scope_does_not_claim_arbitrary_history_or_full_service() -> None:
    evidence = _evidence()
    assert "whole 128-token KV tiles" in evidence["scope"]["new_event"]
    assert "partial KV tiles" in evidence["scope"]["not_covered"]
    assert "do not constitute a complete arbitrary-history cost map" in evidence["limitations"][0]
    text = REPORT.read_text(encoding="utf-8")
    assert "三个差值点不是完整成本映射" in text
    assert "P102" in text
