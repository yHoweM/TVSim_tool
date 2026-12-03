from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa2_thermal/qwen35_sa2_thermal_v1.json"
EXPECTED = {
    "p1_sa2_d4t8_fixed_prefill": ("p1_sa1_d4t8_fixed_prefill", 56),
    "p1_sa2_d8t16_fixed_prefill": ("p1_sa1_d8t16_fixed_prefill", 56),
}


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P80 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p80_backend_reuse_is_exact_sa_invariance_not_a_new_run_claim() -> None:
    evidence = _evidence()
    assert {row["configuration"] for row in evidence["results"]} == set(EXPECTED)
    for row in evidence["results"]:
        base, delta = EXPECTED[row["configuration"]]
        assert row["backend_reused_from"] == base
        assert row["joint_cycle_change"] == delta
        assert row["dram_requests"] == 192
        assert "SA is not a D-side graph parameter" in row["backend_reuse_reason"]
        assert "no new backend execution" in row["joint_feedback_event_sha256_source"]
    assert "No new BookSim2 or Ramulator2 execution" in evidence["limitations"][0]


def test_p80_six_new_hotspot_points_conserve_power() -> None:
    evidence = _evidence()
    assert evidence["summary"]["new_hotspot_points"] == 6
    assert evidence["summary"]["points_below_85c"] == 6
    for row in evidence["results"]:
        assert {point["scenario"] for point in row["thermal"]} == {"short", "mixed", "long"}
        for point in row["thermal"]:
            assert math.isclose(sum(point["power_breakdown_w"].values()), point["average_power_w"], rel_tol=1e-9)
            assert point["thermal_derating_required"] is False
            assert point["sustained_output_tokens_per_second"] == point["baseline_output_tokens_per_second"]
            assert "Simulation complete" in (ROOT / point["artifact_dir"] / "hotspot.log").read_text(encoding="utf-8")


def test_p80_sa2_roles_and_mixed_results_match_current_evidence() -> None:
    evidence = _evidence()
    for row in evidence["results"]:
        if row["configuration"].endswith("d4t8_fixed_prefill"):
            assert "energy_per_output_token_j" in row["coarse_roles"]
            expected_power = 1.7132
            expected_temp = 51.71
        else:
            assert "edp_j_s" in row["coarse_roles"]
            expected_power = 1.7667
            expected_temp = 51.72
        mixed = next(point for point in row["thermal"] if point["scenario"] == "mixed")
        assert mixed["average_power_w"] == pytest.approx(expected_power, abs=1e-4)
        assert mixed["max_temperature_c"] == pytest.approx(expected_temp, abs=1e-3)


def test_p80_scope_does_not_change_balanced_recommendation_automatically() -> None:
    evidence = _evidence()
    assert evidence["summary"]["max_temperature_c"] == pytest.approx(51.88)
    assert "does not replace the balanced candidate" in evidence["limitations"][3]
    assert "small-prefix" in evidence["limitations"][1]
