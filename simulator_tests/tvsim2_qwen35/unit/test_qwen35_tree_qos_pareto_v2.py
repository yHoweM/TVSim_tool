from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_tree_qos_pareto import _is_dominated

ROOT = Path(__file__).resolve().parents[3]
P59 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto_v2/qwen35_tree_qos_pareto_v2_v1.json"


def test_p59_has_three_scenarios_and_eighteen_rows() -> None:
    evidence = json.loads(P59.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_tree_qos_pareto_v2.v1"
    assert len(evidence["scenarios"]) == 3
    for scenario in evidence["scenarios"]:
        assert len(scenario["results"]) == 6
        assert {row["d_hardware"] for row in scenario["results"]} == {"d4t8", "d8t8", "d8t16"}
        areas = {
            hardware: next(row for row in scenario["results"] if row["d_hardware"] == hardware)["d_area_mm2"]
            for hardware in ("d4t8", "d8t8", "d8t16")
        }
        assert areas["d4t8"] < areas["d8t8"] < areas["d8t16"]
        for row in scenario["results"]:
            assert "events" not in row
            assert row["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9


def test_p59_qos_uses_same_hardware_p_only_baseline() -> None:
    evidence = json.loads(P59.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        rows = scenario["results"]
        for hardware in ("d4t8", "d8t8", "d8t16"):
            baseline = next(row for row in rows if row["configuration"] == f"{hardware}_p_only_fair")
            assert baseline["qos"]["feasible"]
            for row in (row for row in rows if row["d_hardware"] == hardware):
                assert row["qos"]["p95_ttft_ratio_vs_same_hardware_p_only"] == pytest.approx(
                    row["p95_ttft_cycles"] / baseline["p95_ttft_cycles"]
                )
                assert row["qos"]["p95_tpot_ratio_vs_same_hardware_p_only"] == pytest.approx(
                    row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"]
                )
                expected = (
                    row["qos"]["p95_ttft_ratio_vs_same_hardware_p_only"] <= 1.05
                    and row["qos"]["p95_tpot_ratio_vs_same_hardware_p_only"] <= 1.10
                )
                assert row["qos"]["feasible"] == expected


def test_p59_pareto_and_objective_selections_match_rows() -> None:
    evidence = json.loads(P59.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        feasible = [row for row in scenario["results"] if row["qos"]["feasible"]]
        fixed = [row for row in feasible if row["configuration"].endswith("fixed_prefill")]
        expected_pareto = [
            row["configuration"] for row in fixed
            if not any(_is_dominated(row, other) for other in fixed if other is not row)
        ]
        selection = scenario["selection"]
        assert selection["fixed_pd_area_energy_edp_throughput_pareto"] == expected_pareto
        assert selection["lowest_energy_per_token"] == min(
            feasible, key=lambda row: row["energy_per_output_token_j"]
        )["configuration"]
        assert selection["lowest_edp"] == min(feasible, key=lambda row: row["edp_j_s"])["configuration"]
        assert selection["highest_throughput"] == max(
            feasible, key=lambda row: row["aggregate_output_tokens_per_second"]
        )["configuration"]


def test_p59_summary_matches_scenario_selections() -> None:
    evidence = json.loads(P59.read_text(encoding="utf-8"))
    scenarios = evidence["scenarios"]
    assert evidence["summary"]["lowest_energy_selections"] == [
        scenario["selection"]["lowest_energy_per_token"] for scenario in scenarios
    ]
    assert evidence["summary"]["pareto_selections"] == [
        scenario["selection"]["fixed_pd_area_energy_edp_throughput_pareto"]
        for scenario in scenarios
    ]
