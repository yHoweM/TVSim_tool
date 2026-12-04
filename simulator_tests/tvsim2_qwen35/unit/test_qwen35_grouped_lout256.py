from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_lout256/qwen35_grouped_lout256_v1.json"
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p97_Qwen35_G1G2G4完整Lout256锚点积分_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P97 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p97_anchor_coverage_and_held_out_validation() -> None:
    evidence = _evidence()
    assert evidence["anchor_histories"] == [1024, 1025, 1152, 1153, 1280]
    assert evidence["held_out_history"] == 1089
    assert len(evidence["validation"]) == 12
    for group in (1, 2, 4):
        assert sorted(evidence["anchors"][f"g{group}"], key=int) == ["1024", "1025", "1152", "1153", "1280"]
    assert evidence["summary"]["max_absolute_held_out_cycle_error_percent"] < 0.1
    assert evidence["summary"]["max_absolute_held_out_energy_error_percent"] < 0.1


def test_p97_g1_reproduces_p66_lout256_integration() -> None:
    evidence = _evidence()
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    reference = next(
        row for row in p66["single_request"]["results"]
        if row["configuration"] == "p4_sa1_d16t16_dtree_b8_lin1024_lout256"
    )
    row = evidence["results"][0]
    assert row["group_size"] == 1
    assert row["decode_cycles"] == pytest.approx(reference["decode_cycles"])
    assert row["dynamic_energy_j"] == pytest.approx(reference["decode_dynamic_energy_j"])


def test_p97_full_lout_identities_and_real_group_artifacts() -> None:
    evidence = _evidence()
    first = evidence["results"][0]
    for row in evidence["results"]:
        group = row["group_size"]
        assert row["effective_batch"] == 8 * group
        assert row["cached_decode_steps"] == 255
        assert row["cached_output_tokens"] == 8 * group * 255
        assert row["decode_time_s"] == pytest.approx(row["decode_cycles"] / 500e6)
        assert row["cached_output_tokens_per_second"] == pytest.approx(row["cached_output_tokens"] / row["decode_time_s"])
        assert row["dynamic_energy_per_cached_token_j"] == pytest.approx(row["dynamic_energy_j"] / row["cached_output_tokens"])
        assert row["speedup_vs_serial_g1"] == pytest.approx(group * first["decode_cycles"] / row["decode_cycles"])
        expected_macs = sum(independent_dtree_macs(8 * group, history)["total"] for history in range(1024, 1279))
        assert row["integrated_padded_macs"] == expected_macs
        if group > 1:
            for history in (1025, 1089, 1152, 1153, 1280):
                path = ROOT / f"model_validation/evidence/tvsim2_qwen35/qwen35_grouped_lout256/anchors/g{group}_b{8 * group}_h{history}.json"
                artifact = json.loads(path.read_text(encoding="utf-8"))
                assert artifact["history_tokens"] == history
                assert artifact["event"]["operation_count"] == artifact["operation_count"]
                assert artifact["mac_audit"]["graph"]["total_padded"] == artifact["total_padded_macs"]


def test_p97_scope_does_not_claim_full_mixed_service() -> None:
    evidence = _evidence()
    assert "255 cached Decode steps" in evidence["scope"]["workload"]
    assert "P-side utilization" in evidence["scope"]["not_covered"]
    assert "not 255 separate operation-level event replays" in evidence["limitations"][0]
    text = REPORT.read_text(encoding="utf-8")
    assert "不包含Prefill和P侧利用率" in text
    assert "不是端到端TTFT" in text
    assert "P98" in text
