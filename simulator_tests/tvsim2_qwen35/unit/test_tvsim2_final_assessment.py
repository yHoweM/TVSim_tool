from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/tvsim2_final_assessment/tvsim2_final_assessment_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p79_TVSIM2_最终候选评估包_20261202.md"
RECOMMENDED = "p4_sa1_d16t16_fixed_prefill"
BALANCED_ALTERNATIVE = "p1_sa1_d8t16_fixed_prefill"
FINALISTS = {
    "p1_sa1_d4t8_fixed_prefill",
    BALANCED_ALTERNATIVE,
    "p1_sa2_d4t8_fixed_prefill",
    "p1_sa2_d8t16_fixed_prefill",
    "p4_sa1_d12t16_fixed_prefill",
    RECOMMENDED,
    "p2_sa1_d8t16_fixed_prefill",
    "p8_sa2_d4t8_p_only_fair",
}


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P79 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p79_evidence_index_is_complete_and_hash_linked() -> None:
    evidence = _evidence()
    assert set(evidence["evidence_index"]) == {
        "P67_unified_top8", "P68_coarse_fine_rank", "P76_candidate_noc",
        "P77_air_thermal", "P78_candidate_dram", "P80_sa2_thermal", "P81_p2_evaluation",
        "P82_uncore_reevaluation", "P84_p8_ponly_evaluation",
    }
    for item in evidence["evidence_index"].values():
        path = ROOT / item["path"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    assert all(evidence["coverage_checklist"].values())
    assert evidence["coarse_fine_validation"]["min_spearman"] == 1.0
    assert evidence["coarse_fine_validation"]["total_pairwise_inversions"] == 0


def test_p79_recommendation_is_throughput_first_with_quantified_comparison() -> None:
    evidence = _evidence()
    recommendation = evidence["recommendation"]
    assert recommendation["configuration"] == RECOMMENDED
    selected = next(row for row in evidence["top8"] if row["configuration"] == RECOMMENDED)
    throughput = selected["mixed_metrics"]["aggregate_output_tokens_per_second"]
    assert throughput == max(
        row["mixed_service"]["aggregate_output_tokens_per_second"]
        for row in evidence["finalists"] if row["configuration"].endswith("fixed_prefill")
    )
    assert selected["detailed_backend_and_thermal_coverage"] is True
    assert recommendation["nominal_logic_area_mm2"] == pytest.approx(83.2190, abs=1e-3)
    assert recommendation["alternatives"][BALANCED_ALTERNATIVE].startswith("balanced low-area")
    comparison = recommendation["quantified_comparison"]["vs_p4_d12"]
    assert comparison["area_change_percent"] == pytest.approx(3.1945396475)
    assert comparison["energy_per_token_change_percent"] == pytest.approx(0.3941481072)
    assert comparison["throughput_change_percent"] == pytest.approx(0.6028670636)
    p8 = next(
        row for row in evidence["finalists"]
        if row["configuration"] == "p8_sa2_d4t8_p_only_fair"
    )
    assert p8["mixed_service"]["aggregate_output_tokens_per_second"] > throughput
    p8_comparison = recommendation["quantified_comparison"]["vs_p8_ponly"]
    assert p8_comparison["throughput_change_percent"] == pytest.approx(1.5004392249)
    assert p8_comparison["area_change_percent"] == pytest.approx(171.3217695972)
    assert p8_comparison["energy_per_token_change_percent"] == pytest.approx(134.3913516709)
    assert "P67 service model" in recommendation["status"]
    assert "full-trace throughput guarantee" in recommendation["status"]
    assert "current P67 service model" in recommendation["alternatives"]["p8_sa2_d4t8_p_only_fair"]


def test_p79_finalists_have_matching_fine_backend_and_thermal_coverage() -> None:
    evidence = _evidence()
    finalists = {row["configuration"]: row for row in evidence["finalists"]}
    assert set(finalists) == FINALISTS
    for name, row in finalists.items():
        assert row["fine_backend"]["noc_packets"] > 0
        assert row["fine_backend"]["dram_requests"] == 192
        assert row["fine_backend"]["dram_queue_retries"] == 0
        assert row["air_thermal"]["max_temperature_c"] < 85
        assert row["air_thermal"]["thermal_derating_required"] is False
        assert row["air_thermal"]["sustained_output_tokens_per_second"] == row["mixed_service"]["aggregate_output_tokens_per_second"]
        if name in {"p1_sa2_d4t8_fixed_prefill", "p1_sa2_d8t16_fixed_prefill"}:
            assert row["backend_reused_from"] == name.replace("sa2", "sa1")
    assert finalists[RECOMMENDED]["fine_backend"]["joint_noc_dram_cycle_change"] == 72
    with (EVIDENCE.parent / "finalist_metrics.csv").open(newline="", encoding="utf-8") as handle:
        assert {row["configuration"] for row in csv.DictReader(handle)} == FINALISTS


def test_p79_scope_and_limitations_prevent_overclaiming() -> None:
    evidence = _evidence()
    assert "not a global optimum" in evidence["recommendation"]["status"]
    assert "global optimum" in evidence["scope"]["not_claimed"]
    assert "small early prefixes" in evidence["limitations"][1]
    assert "P84" in evidence["limitations"][4]
    text = REPORT.read_text(encoding="utf-8")
    assert "全局最优或冻结芯片" in text
    assert "P8/P-only已有P84专属后端与热证据" in text
    assert "TVSim2单元回归通过" in text
