from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service import load_service_inputs

ROOT = Path(__file__).resolve().parents[3]
P55 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_qos_dse/qwen35_dcore_qos_dse_v1.json"


def test_p55_loader_defaults_to_d8_and_supports_d4() -> None:
    *_, default_decode, default_p_static, default_d_static = load_service_inputs()
    *_, explicit_decode, explicit_p_static, explicit_d_static = load_service_inputs("d8")
    assert default_p_static == explicit_p_static
    assert default_d_static == explicit_d_static
    for resource in ("P", "D"):
        default = default_decode(resource, 1024)
        explicit = explicit_decode(resource, 1024)
        assert default.cycles == explicit.cycles
        assert default.dram_bytes == explicit.dram_bytes
        assert default.dynamic_energy_j == explicit.dynamic_energy_j
    *_, d4_decode, _, d4_static = load_service_inputs("d4")
    assert d4_decode("D", 1024).cycles > explicit_decode("D", 1024).cycles
    assert d4_static < explicit_d_static


def test_p55_has_three_scenarios_and_eighteen_hardware_policy_rows() -> None:
    evidence = json.loads(P55.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_dcore_qos_dse.v1"
    assert len(evidence["scenarios"]) == 3
    for scenario in evidence["scenarios"]:
        assert len(scenario["results"]) == 6
        assert {row["d_hardware"] for row in scenario["results"]} == {"d4", "d8"}
        for row in scenario["results"]:
            assert "events" not in row
            assert row["d_sram_banks"] > 0
            assert row["d_area_mm2"] > 0
            assert row["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9
        d4 = next(row for row in scenario["results"] if row["d_hardware"] == "d4")
        d8 = next(row for row in scenario["results"] if row["d_hardware"] == "d8")
        assert d8["d_area_mm2"] > d4["d_area_mm2"]


def test_p55_qos_uses_same_hardware_p_only_baseline() -> None:
    evidence = json.loads(P55.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        rows = scenario["results"]
        for hardware in ("d4", "d8"):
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


def test_p55_selections_and_summary_match_feasible_rows() -> None:
    evidence = json.loads(P55.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        feasible = [row for row in scenario["results"] if row["qos"]["feasible"]]
        selection = scenario["selection"]
        assert selection["feasible_configurations"] == [row["configuration"] for row in feasible]
        assert selection["lowest_energy_per_token"] == min(
            feasible, key=lambda row: row["energy_per_output_token_j"]
        )["configuration"]
        assert selection["lowest_edp"] == min(feasible, key=lambda row: row["edp_j_s"])["configuration"]
        assert selection["highest_throughput"] == max(
            feasible, key=lambda row: row["aggregate_output_tokens_per_second"]
        )["configuration"]
    assert evidence["summary"]["lowest_energy_selections"] == [
        scenario["selection"]["lowest_energy_per_token"] for scenario in evidence["scenarios"]
    ]
