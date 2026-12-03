from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service import load_service_inputs
from model_validation.runners.tvsim2_qwen35.run_qwen35_tree_qos_pareto import _is_dominated

ROOT = Path(__file__).resolve().parents[3]
P57 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto/qwen35_tree_qos_pareto_v1.json"


def test_p57_loader_supports_d4_d8_t8_and_preserves_default() -> None:
    *_, default_decode, _, default_static = load_service_inputs()
    *_, t16_decode, _, t16_static = load_service_inputs("d8", trees_per_core=16)
    assert default_static == t16_static
    assert default_decode("D", 1024).cycles == t16_decode("D", 1024).cycles
    *_, t8_decode, _, t8_static = load_service_inputs("d8", trees_per_core=8)
    assert t8_static < t16_static
    assert t8_decode("D", 1024).cycles > t16_decode("D", 1024).cycles
    *_, d4t8_decode, _, d4t8_static = load_service_inputs("d4", trees_per_core=8)
    *_, d4t16_decode, _, d4t16_static = load_service_inputs("d4", trees_per_core=16)
    assert d4t8_static < d4t16_static
    assert d4t8_decode("D", 1024).cycles > 0
    with pytest.raises(ValueError):
        load_service_inputs("d4", trees_per_core=5)


def test_p57_has_three_scenarios_and_eighteen_rows() -> None:
    evidence = json.loads(P57.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_tree_qos_pareto.v1"
    assert len(evidence["scenarios"]) == 3
    for scenario in evidence["scenarios"]:
        assert len(scenario["results"]) == 6
        assert {row["d_hardware"] for row in scenario["results"]} == {"d4t16", "d8t8", "d8t16"}
        areas = {
            hardware: next(row for row in scenario["results"] if row["d_hardware"] == hardware)["d_area_mm2"]
            for hardware in ("d4t16", "d8t8", "d8t16")
        }
        assert areas["d4t16"] < areas["d8t8"] < areas["d8t16"]
        for row in scenario["results"]:
            assert "events" not in row
            assert row["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9


def test_p57_qos_and_pareto_selections_match_rows() -> None:
    evidence = json.loads(P57.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        rows = scenario["results"]
        for hardware in ("d4t16", "d8t8", "d8t16"):
            baseline = next(row for row in rows if row["configuration"] == f"{hardware}_p_only_fair")
            for row in (row for row in rows if row["d_hardware"] == hardware):
                expected = (
                    row["qos"]["p95_ttft_ratio_vs_same_hardware_p_only"] <= 1.05
                    and row["qos"]["p95_tpot_ratio_vs_same_hardware_p_only"] <= 1.10
                )
                assert row["qos"]["feasible"] == expected
                assert row["qos"]["p95_tpot_ratio_vs_same_hardware_p_only"] == pytest.approx(
                    row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"]
                )
        feasible = [row for row in rows if row["qos"]["feasible"]]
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


def test_p57_summary_matches_scenario_selections() -> None:
    evidence = json.loads(P57.read_text(encoding="utf-8"))
    scenarios = evidence["scenarios"]
    assert evidence["summary"]["lowest_energy_selections"] == [
        scenario["selection"]["lowest_energy_per_token"] for scenario in scenarios
    ]
    assert evidence["summary"]["pareto_selections"] == [
        scenario["selection"]["fixed_pd_area_energy_edp_throughput_pareto"]
        for scenario in scenarios
    ]
