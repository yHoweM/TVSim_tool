from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_interpolation/qwen35_variable_history_interpolation_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p104_Qwen35_可变History成本插值误差_20261204.md"
FIELDS = ("cycles", "dram_total_bytes", "dynamic_energy_j")


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P104 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p104_held_out_event_conserves_macs_weights_private_traffic_and_tiles() -> None:
    evidence = _evidence()
    result = evidence["held_out_result"]
    artifact = json.loads((ROOT / result["artifact"]).read_text(encoding="utf-8"))
    expected_macs = sum(independent_dtree_macs(8, history)["total"] for history in (1025, 1153))
    assert result["request_histories"] == [1025, 1153]
    assert result["total_padded_macs"] == expected_macs
    assert artifact["mac_audit"]["graph"]["total_padded"] == expected_macs
    assert sum(core["mac_count"] for core in artifact["event"]["per_core"]) == expected_macs
    for field, expected in artifact["expected_private_bytes"].items():
        assert result["dram_private_bytes"][field] == expected
        assert artifact["event"][field] == expected
    p95 = json.loads((ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json").read_text(encoding="utf-8"))
    assert result["dram_weight_bytes"] == p95["results"][0]["dram_weight_bytes"]
    audit = result["partial_tile_audit"]
    assert audit["short_request"]["tile_index"] == 8
    assert audit["long_request"]["tile_index"] == 9
    assert audit["short_request"]["token_histogram"] == {"1": 3328}
    assert audit["long_request"]["token_histogram"] == {"1": 3328}
    for request_audit in audit.values():
        assert request_audit["operation_counts"] == {
            "kv_read": 256,
            "decode_gqa_qk": 1024,
            "decode_gqa_softmax": 1024,
            "decode_gqa_pv": 2048,
        }
    assert result["speedup_vs_serial_g1"] == pytest.approx(
        result["serial_g1_baseline"]["cycles"] / result["cycles"]
    )


def test_p104_all_five_real_pairs_have_recomputable_prediction_errors() -> None:
    evidence = _evidence()
    rows = evidence["validation"]
    assert [row["source"] for row in rows] == ["P100", "P101", "P102", "P103", "P104 held-out"]
    assert [row["request_histories"] for row in rows] == [
        [1024, 1152], [1024, 1280], [1025, 1152], [1024, 1026], [1025, 1153]
    ]
    for row in rows:
        assert (ROOT / row["artifact"]).is_file()
        for field in FIELDS:
            expected = 100 * (row["predicted_from_equal_history_g2_max"][field] / row["actual"][field] - 1)
            assert row["prediction_error_percent"][field] == pytest.approx(expected)
            assert row["absolute_prediction_error_percent"][field] == pytest.approx(abs(expected))
    assert evidence["summary"]["max_absolute_error_percent"] == {
        field: max(row["absolute_prediction_error_percent"][field] for row in rows)
        for field in FIELDS
    }


def test_p104_held_out_point_is_not_fitted_and_matches_real_event() -> None:
    evidence = _evidence()
    result = evidence["held_out_result"]
    held_out = evidence["validation"][-1]
    assert "no error fitting or correction" in evidence["scope"]["validation"]
    assert held_out["source"] == "P104 held-out"
    assert held_out["actual"] == {field: result[field] for field in FIELDS}
    assert evidence["summary"]["held_out_error_percent"] == held_out["prediction_error_percent"]
    assert evidence["summary"]["validated_pairs"] == 5
    for field in FIELDS:
        assert evidence["summary"]["max_absolute_error_percent"][field] >= held_out["absolute_prediction_error_percent"][field]


def test_p104_scope_limits_error_envelope_and_service_claims() -> None:
    evidence = _evidence()
    assert "not an arbitrary-history proof" in evidence["scope"]["covered_envelope"]
    assert "not a universal arbitrary-history accuracy bound" in evidence["limitations"][0]
    assert "no throughput, TPOT or energy-per-token benefit is claimed" in evidence["limitations"][2]
    text = REPORT.read_text(encoding="utf-8")
    assert "不是任意history的普遍误差上界" in text
    assert "P105" in text
