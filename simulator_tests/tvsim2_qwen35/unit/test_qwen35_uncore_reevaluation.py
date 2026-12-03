from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_uncore_reevaluation/qwen35_uncore_reevaluation_v1.json"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P82 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p82_legacy_sum_is_replaced_by_explicit_area_scenarios() -> None:
    evidence = _evidence()
    assert evidence["legacy_audit"]["withdrawn_sum_mm2"] == 82.232
    assert len(evidence["area_scenarios"]) == 9
    d12 = next(row for row in evidence["area_scenarios"] if row["configuration"].endswith("d12t16_fixed_prefill") and row["tier"] == "nominal")
    d16 = next(row for row in evidence["area_scenarios"] if row["configuration"].endswith("d16t16_fixed_prefill") and row["tier"] == "nominal")
    assert d12["logic_mm2"] == pytest.approx(78.9371, abs=1e-3)
    assert d16["logic_mm2"] == pytest.approx(83.2190, abs=1e-3)
    assert d12["stack_outline_mm2"] == 80.0
    assert d16["density_gb_per_mm2_per_dram_die"] == pytest.approx(0.3845, abs=1e-4)
    for row in evidence["area_scenarios"]:
        if row["configuration"] != "p8_sa2_d4t8_p_only_fair":
            assert row["within_80_160_outline"] is True
            assert row["within_0_2_0_4_density"] is True


def test_p82_uncore_power_sweep_is_monotonic_and_conserves_power() -> None:
    evidence = _evidence()
    rows = evidence["thermal_sensitivity"]
    assert [row["extra_uncore_power_w"] for row in rows] == [0.0, 5.0, 10.0, 20.0, 40.0, 80.0]
    powers = [row["total_power_w"] for row in rows]
    temperatures = [row["max_temperature_c"] for row in rows]
    assert powers == pytest.approx([3.00532436 + extra for extra in [0, 5, 10, 20, 40, 80]], abs=1e-6)
    assert temperatures == sorted(temperatures)
    assert temperatures[0] == pytest.approx(52.70, abs=1e-3)
    for row in rows:
        assert "Simulation complete" in (ROOT / row["artifact_dir"] / "hotspot.log").read_text(encoding="utf-8")


def test_p82_throughput_first_recommendation_uses_current_metrics() -> None:
    evidence = _evidence()
    assert evidence["recommendation"]["configuration"] == "p4_sa1_d16t16_fixed_prefill"
    comparison = evidence["throughput_comparison"]
    assert comparison["p8_over_d16_throughput_percent"] == pytest.approx(1.500439, abs=1e-6)
    assert comparison["p8_over_d16_area_percent"] == pytest.approx(171.321770, abs=1e-6)
    assert comparison["p8_over_d16_energy_per_token_percent"] == pytest.approx(134.391352, abs=1e-6)
    assert comparison["d16_over_d12_throughput_percent"] == pytest.approx(0.602867, abs=1e-6)


def test_p82_scope_does_not_tune_temperature_or_hide_area_gap() -> None:
    evidence = _evidence()
    assert "not a target to tune toward" in evidence["scope"]["temperature_interpretation"]
    assert "approximately 30-mm2 logic die is not feasible" in evidence["limitations"][0]
    assert "not foundry or P&R proof" in evidence["limitations"][1]
    assert "has not completed equivalent" in evidence["limitations"][3]
