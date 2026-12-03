from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
P58 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_d4_tree_count_dse/qwen35_d4_tree_count_dse_v1.json"


def test_p58_has_twenty_four_rows_across_d4_tree_counts() -> None:
    evidence = json.loads(P58.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_dtree_count_dse.v1"
    assert len(evidence["results"]) == 24
    for lout in (256, 512, 1024):
        subset = [row for row in evidence["results"] if row["output_tokens"] == lout]
        assert len(subset) == 8
        assert {row["trees_per_d_core"] for row in subset} == {4, 8, 16, 32}
        assert {row["decode_mode"] for row in subset} == {"p_only", "dtree"}
        for row in subset:
            assert row["d_hardware"] == "d4"
            assert row["total_d_trees"] == 4 * row["trees_per_d_core"]
            assert row["cached_decode_steps"] == lout - 1
            assert row["total_cycles"] == pytest.approx(row["prefill_cycles"] + row["decode_cycles"])


def test_p58_new_tree_anchors_and_heldout_errors_are_audited() -> None:
    evidence = json.loads(P58.read_text(encoding="utf-8"))
    assert set(evidence["new_anchors"]) == {"4", "8", "32"}
    for trees, anchors in evidence["new_anchors"].items():
        assert len(anchors) == 17
        assert set(map(int, anchors)) == set(evidence["new_anchor_histories"])
        assert all(row["trees_per_core"] == int(trees) for row in anchors.values())
        assert all(row["sram_organization"]["core_count"] == 4 for row in anchors.values())
    assert len(evidence["validation"]) == 6
    for row in evidence["validation"]:
        assert row["trees_per_core"] in {4, 8, 32}
        assert row["history_tokens"] in {1089, 1985}
        assert abs(row["cycle_error_percent"]) < 0.02
        assert abs(row["energy_error_percent"]) < 0.02


def test_p58_t16_reproduces_p54_d4_rows() -> None:
    evidence = json.loads(P58.read_text(encoding="utf-8"))
    assert len(evidence["source_reproduction"]) == 6
    for row in evidence["source_reproduction"]:
        assert row["dtree_count_configuration"].startswith("8p_d4t16_")
        assert row["p54_configuration"].startswith("8p_d4_")
        assert abs(row["cycle_error_percent"]) < 1e-9
        assert abs(row["energy_error_percent"]) < 1e-9


def test_p58_energy_and_same_hardware_comparisons_match_rows() -> None:
    evidence = json.loads(P58.read_text(encoding="utf-8"))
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
            f"8p_d4t{row['trees_per_d_core']}_p_only_b8_lin1024_lout{row['output_tokens']}"
        ]
        comparison = row["comparison_vs_same_hardware_p_only"]
        assert comparison["energy_reduction_percent"] == pytest.approx(
            100 * (1 - row["energy_j"] / baseline["energy_j"])
        )
        assert comparison["edp_reduction_percent"] == pytest.approx(
            100 * (1 - row["edp_j_s"] / baseline["edp_j_s"])
        )


def test_p58_summary_matches_rows() -> None:
    evidence = json.loads(P58.read_text(encoding="utf-8"))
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
