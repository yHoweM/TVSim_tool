from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/qwen35_air_thermal_v1.json"
EXPECTED_CONFIGS = {
    "p1_sa1_d4t8_fixed_prefill",
    "p1_sa1_d8t16_fixed_prefill",
    "p4_sa1_d12t16_fixed_prefill",
    "p4_sa1_d16t16_fixed_prefill",
}


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P77 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p77_covers_four_candidates_and_three_service_scenarios() -> None:
    evidence = _evidence()
    assert len(evidence["results"]) == evidence["summary"]["point_count"] == 12
    assert {row["configuration"] for row in evidence["results"]} == EXPECTED_CONFIGS
    assert {row["scenario"] for row in evidence["results"]} == {"short", "mixed", "long"}
    for name in EXPECTED_CONFIGS:
        assert sum(row["configuration"] == name for row in evidence["results"]) == 3


def test_p77_power_breakdowns_and_service_energy_are_conserved() -> None:
    evidence = _evidence()
    for row in evidence["results"]:
        assert math.isclose(
            sum(row["power_breakdown_w"].values()), row["average_power_w"], rel_tol=1e-9
        )
        assert math.isclose(
            row["average_power_w"] * row["service_makespan_s"], row["service_energy_j"], rel_tol=1e-9
        )
        ptrace = (ROOT / row["artifact_dir"] / "power.ptrace").read_text(encoding="utf-8").splitlines()
        names = ptrace[0].split("\t")
        powers = list(map(float, ptrace[1].split("\t")))
        assert set(names) == set(row["power_breakdown_w"])
        assert math.isclose(sum(powers), row["average_power_w"], rel_tol=1e-8)


def test_p77_hotspot_completed_and_sustained_performance_is_bounded() -> None:
    evidence = _evidence()
    assert evidence["summary"]["points_below_85c"] == 12
    assert evidence["summary"]["max_temperature_c"] == pytest.approx(52.85)
    assert evidence["summary"]["all_sustained_throughput_unchanged"] is True
    for row in evidence["results"]:
        assert 50.0 < row["max_temperature_c"] <= 52.851
        assert row["thermal_derating_required"] is False
        assert row["sustained_output_tokens_per_second"] == row["baseline_output_tokens_per_second"]
        log = (ROOT / row["artifact_dir"] / "hotspot.log").read_text(encoding="utf-8")
        assert "Simulation complete" in log
        assert (ROOT / row["artifact_dir"] / "out.steady").stat().st_size > 1000


def test_p77_floorplan_and_evidence_scope_keep_proxy_boundaries() -> None:
    evidence = _evidence()
    for row in evidence["results"]:
        lines = (ROOT / row["artifact_dir"] / "logic.flp").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 5
        area = sum(float(line.split("\t")[1]) * float(line.split("\t")[2]) for line in lines)
        assert area == pytest.approx(80e-6, rel=1e-8)
    assert "no transient" in evidence["scope"]["model"]
    assert "proxies" in evidence["scope"]["power"]
    assert "not closed" in evidence["limitations"][1]
