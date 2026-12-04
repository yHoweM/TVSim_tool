from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_leakage_thermal_feedback import (
    _scaled_leakage,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_leakage_thermal_feedback/qwen35_leakage_thermal_feedback_v1.json"
P84 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p8_ponly_evaluation/qwen35_p8_ponly_evaluation_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p93_Qwen35_温度依赖漏电HotSpot反馈_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P93 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p93_leakage_scaling_changes_only_static_sram_blocks() -> None:
    baseline = {
        "P_SRAM": 3.0, "D_SRAM": 1.0,
        "P_Compute": 2.0, "D_Compute": 0.0, "Uncore_NoC_MC": 0.5,
    }
    scaled = _scaled_leakage(baseline, 55.0, 0.01)
    assert scaled["P_SRAM"] == pytest.approx(3.15)
    assert scaled["D_SRAM"] == pytest.approx(1.05)
    for name in ("P_Compute", "D_Compute", "Uncore_NoC_MC"):
        assert scaled[name] == baseline[name]
    assert _scaled_leakage(baseline, 55.0, 0.0) == baseline
    with pytest.raises(ValueError):
        _scaled_leakage(baseline, 55.0, -0.01)


def test_p93_all_nine_points_converge_and_alpha_zero_reproduces_p84() -> None:
    evidence = _evidence()
    p84 = json.loads(P84.read_text(encoding="utf-8"))
    assert len(evidence["results"]) == 9
    assert evidence["summary"]["point_count"] == 9
    assert evidence["summary"]["all_converged"] is True
    assert evidence["summary"]["points_below_85c"] == 9
    for row in evidence["results"]:
        assert row["iterations"][-1]["fixed_point"] is True
        source = next(item for item in p84["thermal"] if item["scenario"] == row["scenario"])
        if row["alpha_per_c_assumption"] == 0:
            assert len(row["iterations"]) == 1
            assert row["final_average_power_w"] == source["average_power_w"]
            assert row["final_max_temperature_c"] == source["max_temperature_c"]
            assert row["power_change_w"] == 0
            assert row["temperature_change_c"] == 0


def test_p93_fixed_point_power_identity_and_hotspot_artifacts_hold() -> None:
    evidence = _evidence()
    p84 = json.loads(P84.read_text(encoding="utf-8"))
    for row in evidence["results"]:
        source = next(item for item in p84["thermal"] if item["scenario"] == row["scenario"])
        final = row["iterations"][-1]
        expected = _scaled_leakage(
            source["power_breakdown_w"], final["max_temperature_c"],
            row["alpha_per_c_assumption"],
        )
        assert final["power_breakdown_w"] == expected
        assert final["updated_power_breakdown_w"] == expected
        assert final["average_power_w"] == pytest.approx(sum(expected.values()))
        for name in source["power_breakdown_w"]:
            if name not in {"P_SRAM", "D_SRAM"}:
                assert final["power_breakdown_w"][name] == source["power_breakdown_w"][name]
        point = ROOT / final["artifact_dir"]
        assert hashlib.sha256((point / "power.ptrace").read_bytes()).hexdigest() == final["power_sha256"]
        assert hashlib.sha256((point / "out.steady").read_bytes()).hexdigest() == final["steady_sha256"]
        assert "Simulation complete" in (point / "hotspot.log").read_text(encoding="utf-8")


def test_p93_assumed_leakage_response_is_monotonic_per_scenario() -> None:
    evidence = _evidence()
    for scenario in ("short", "mixed", "long"):
        rows = sorted(
            (row for row in evidence["results"] if row["scenario"] == scenario),
            key=lambda row: row["alpha_per_c_assumption"],
        )
        assert [row["alpha_per_c_assumption"] for row in rows] == [0.0, 0.005, 0.01]
        assert [row["final_average_power_w"] for row in rows] == sorted(row["final_average_power_w"] for row in rows)
        assert [row["final_max_temperature_c"] for row in rows] == sorted(row["final_max_temperature_c"] for row in rows)
        assert rows[-1]["power_change_w"] > 0
        assert rows[-1]["temperature_change_c"] >= 0
        assert rows[-1]["final_max_temperature_c"] < 85


def test_p93_scope_marks_coefficients_as_assumptions_not_signoff() -> None:
    evidence = _evidence()
    assert "not measured silicon parameters" in evidence["scope"]["coefficients"]
    assert "not transient DTM" in evidence["scope"]["coverage"]
    assert "proxy" in evidence["limitations"][0]
    assert "common maximum temperature" in evidence["limitations"][1]
    text = REPORT.read_text(encoding="utf-8")
    assert "均为敏感性假设，不是实测硅参数" in text
    assert "不是实测漏电、瞬态DTM或热签核" in text
    assert "不据此更新吞吐" in text
