from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import (
    anchor_histories,
    interpolate,
)

ROOT = Path(__file__).resolve().parents[3]
P49 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json"


def test_p49_anchor_contract_excludes_held_out_midpoints() -> None:
    anchors = anchor_histories()
    assert anchors == sorted(set(anchors))
    assert anchors[0] == 1024 and anchors[-1] == 2046
    for boundary in range(1152, 1921, 128):
        assert boundary in anchors and boundary + 1 in anchors
    assert 1089 not in anchors and 1985 not in anchors
    assert interpolate({1024: 100.0, 1152: 228.0}, 1088) == 164.0


def test_p49_has_twelve_full_lout_rows_with_exact_step_histories() -> None:
    evidence = json.loads(P49.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_lout_sequence.v1"
    assert len(evidence["results"]) == 12
    for row in evidence["results"]:
        steps = row["output_tokens"] - 1
        assert row["cached_decode_steps"] == steps
        assert row["history_first"] == 1024
        assert row["history_last"] == 1024 + row["output_tokens"] - 2
        assert len(row["step_cycles"]) == len(row["step_active_energy_j"]) == steps
        assert row["decode_cycles"] == pytest.approx(sum(row["step_cycles"]))
        assert row["total_cycles"] == pytest.approx(row["prefill_cycles"] + row["decode_cycles"])
        assert row["average_tpot_proxy_s"] == pytest.approx(row["decode_time_s"] / steps)


def test_p48_style_idle_energy_is_integrated_without_double_counting() -> None:
    evidence = json.loads(P49.read_text(encoding="utf-8"))
    for row in evidence["results"]:
        assert row["decode_system_energy_j"] == pytest.approx(
            row["decode_active_energy_j"]
            + row["decode_p_idle_sram_energy_j"]
            + row["decode_d_idle_energy_j"]
        )
        assert row["energy_j"] == pytest.approx(
            row["prefill_energy_j"] + row["prefill_d_idle_energy_j"] + row["decode_system_energy_j"]
        )
        assert row["edp_j_s"] == pytest.approx(row["energy_j"] * row["total_time_s"])
        if row["decode_mode"] == "p_only":
            assert row["decode_p_idle_sram_energy_j"] == 0
            assert row["decode_d_idle_energy_j"] > 0
        else:
            assert row["decode_p_idle_sram_energy_j"] > 0
            assert row["decode_d_idle_energy_j"] == 0


def test_p49_held_out_errors_are_measured_against_real_event_runs() -> None:
    evidence = json.loads(P49.read_text(encoding="utf-8"))
    assert len(evidence["validation"]) == 6
    for row in evidence["validation"]:
        assert row["history_tokens"] in {1089, 1985}
        assert row["history_tokens"] not in evidence["anchor_histories"]
        assert row["cycle_error_percent"] == pytest.approx(
            100 * (row["predicted_cycles"] / row["actual_cycles"] - 1)
        )
        assert row["energy_error_percent"] == pytest.approx(
            100 * (row["predicted_active_energy_j"] / row["actual_active_energy_j"] - 1)
        )
        assert abs(row["cycle_error_percent"]) < 0.02
        assert abs(row["energy_error_percent"]) < 0.02


def test_p49_summary_and_same_hardware_comparisons_match_rows() -> None:
    evidence = json.loads(P49.read_text(encoding="utf-8"))
    rows = evidence["results"]
    by_name = {row["configuration"]: row for row in rows}
    for lout in (256, 512, 1024):
        subset = [row for row in rows if row["output_tokens"] == lout]
        summary = evidence["summary"]["by_lout"][f"Lout{lout}"]
        assert summary["lowest_energy_configuration"] == min(subset, key=lambda row: row["energy_j"])["configuration"]
        assert summary["lowest_edp_configuration"] == min(subset, key=lambda row: row["edp_j_s"])["configuration"]
        for row in subset:
            if row["decode_mode"] == "p_only":
                continue
            baseline = by_name[f"8p_{row['d_hardware']}_p_only_b8_lin1024_lout{lout}"]
            comparison = row["comparison_vs_same_hardware_p_only"]
            assert comparison["energy_reduction_percent"] == pytest.approx(
                100 * (1 - row["energy_j"] / baseline["energy_j"])
            )
            assert comparison["edp_reduction_percent"] == pytest.approx(
                100 * (1 - row["edp_j_s"] / baseline["edp_j_s"])
            )
