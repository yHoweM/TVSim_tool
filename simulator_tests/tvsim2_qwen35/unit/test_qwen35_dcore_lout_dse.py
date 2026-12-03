from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
P54 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_lout_dse/qwen35_dcore_lout_dse_v1.json"


def test_p54_has_twenty_four_full_lout_hardware_rows() -> None:
    evidence = json.loads(P54.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_dcore_lout_dse.v1"
    assert len(evidence["results"]) == 24
    for lout in (256, 512, 1024):
        subset = [row for row in evidence["results"] if row["output_tokens"] == lout]
        assert len(subset) == 8
        assert {row["d_hardware"] for row in subset} == {"d1", "d2", "d4", "d8"}
        assert {row["decode_mode"] for row in subset} == {"p_only", "dtree"}
        for row in subset:
            assert row["cached_decode_steps"] == lout - 1
            assert row["total_cycles"] == pytest.approx(row["prefill_cycles"] + row["decode_cycles"])
            assert row["average_tpot_proxy_s"] == pytest.approx(
                row["decode_cycles"] / 500e6 / (lout - 1)
            )


def test_p54_new_d1_d2_anchors_and_heldout_errors_are_audited() -> None:
    evidence = json.loads(P54.read_text(encoding="utf-8"))
    assert set(evidence["new_anchors"]) == {"d1", "d2"}
    for mode, anchors in evidence["new_anchors"].items():
        assert len(anchors) == 17
        assert set(map(int, anchors)) == set(evidence["new_anchor_histories"])
    assert len(evidence["validation"]) == 4
    for row in evidence["validation"]:
        assert row["mode"] in {"d1", "d2"}
        assert row["history_tokens"] in {1089, 1985}
        assert row["history_tokens"] not in evidence["new_anchor_histories"]
        assert row["cycle_error_percent"] == pytest.approx(
            100 * (row["predicted_cycles"] / row["actual_cycles"] - 1)
        )
        assert row["energy_error_percent"] == pytest.approx(
            100 * (row["predicted_active_energy_j"] / row["actual_active_energy_j"] - 1)
        )
        assert abs(row["cycle_error_percent"]) < 0.02
        assert abs(row["energy_error_percent"]) < 0.02


def test_p54_reproduces_all_twelve_p49_rows_with_unified_accounting() -> None:
    evidence = json.loads(P54.read_text(encoding="utf-8"))
    assert len(evidence["source_reproduction"]) == 12
    for row in evidence["source_reproduction"]:
        assert abs(row["cycle_error_percent"]) < 1e-9
        assert abs(row["energy_error_percent"]) < 1e-9


def test_p54_energy_and_same_hardware_comparisons_match_rows() -> None:
    evidence = json.loads(P54.read_text(encoding="utf-8"))
    by_name = {row["configuration"]: row for row in evidence["results"]}
    for row in evidence["results"]:
        assert row["energy_j"] == pytest.approx(
            row["prefill_dynamic_energy_j"]
            + row["decode_dynamic_energy_j"]
            + row["timeline_static_energy_j"]
        )
        assert row["edp_j_s"] == pytest.approx(row["energy_j"] * row["total_time_s"])
        if row["decode_mode"] == "p_only":
            continue
        baseline = by_name[
            f"8p_{row['d_hardware']}_p_only_b8_lin1024_lout{row['output_tokens']}"
        ]
        comparison = row["comparison_vs_same_hardware_p_only"]
        assert comparison["energy_reduction_percent"] == pytest.approx(
            100 * (1 - row["energy_j"] / baseline["energy_j"])
        )
        assert comparison["edp_reduction_percent"] == pytest.approx(
            100 * (1 - row["edp_j_s"] / baseline["edp_j_s"])
        )


def test_p54_summary_matches_rows() -> None:
    evidence = json.loads(P54.read_text(encoding="utf-8"))
    for lout in (256, 512, 1024):
        subset = [row for row in evidence["results"] if row["output_tokens"] == lout]
        summary = evidence["summary"]["by_lout"][f"Lout{lout}"]
        assert summary["lowest_energy_configuration"] == min(
            subset, key=lambda row: row["energy_j"]
        )["configuration"]
        assert summary["lowest_edp_configuration"] == min(
            subset, key=lambda row: row["edp_j_s"]
        )["configuration"]
        assert summary["lowest_cycles_configuration"] == min(
            subset, key=lambda row: row["total_cycles"]
        )["configuration"]
