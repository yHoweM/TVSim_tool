from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_block_leakage_thermal_feedback import (
    _area_weights,
    _block_temperatures,
    _scaled_block_leakage,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_block_leakage_thermal_feedback/qwen35_block_leakage_thermal_feedback_v1.json"
P84 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p8_ponly_evaluation/qwen35_p8_ponly_evaluation_v1.json"
P93 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_leakage_thermal_feedback/qwen35_leakage_thermal_feedback_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p94_Qwen35_SRAM块局部温度漏电反馈_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P94 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p94_area_weights_conserve_partial_cells_and_grid_average(tmp_path: Path) -> None:
    weights = _area_weights((0.25, 0.25, 0.125, 0.125), 4, 4, 1.0)
    assert [index for index, _ in weights] == [8, 9, 12, 13]
    assert [weight for _, weight in weights] == pytest.approx([0.25] * 4)
    assert sum(weight for _, weight in weights) == pytest.approx(1.0)
    (tmp_path / "out.steady").write_text(
        "Layer 8:\n0 323.15\n1 333.15\n2 343.15\n3 353.15\n", encoding="utf-8"
    )
    (tmp_path / "hotspot.config").write_text(
        "-grid_rows 2\n-grid_cols 2\n-s_sink 1.0\n", encoding="utf-8"
    )
    (tmp_path / "stack.lcf").write_text(
        "8\nY\nY\n1.75e6\n6.75e-3\n7.75e-4\nlogic.flp\n", encoding="utf-8"
    )
    (tmp_path / "logic.flp").write_text(
        "P_SRAM 1.0 0.5 0.0 0.0\nD_SRAM 1.0 0.5 0.0 0.5\n", encoding="utf-8"
    )
    blocks = _block_temperatures(tmp_path)
    assert blocks["P_SRAM"]["average_c"] == pytest.approx(75.0)
    assert blocks["D_SRAM"]["average_c"] == pytest.approx(55.0)
    assert blocks["P_SRAM"]["covered_area_m2"] == pytest.approx(0.5)
    assert blocks["D_SRAM"]["max_c"] == pytest.approx(60.0)


def test_p94_scaling_changes_only_static_sram_blocks() -> None:
    baseline = {
        "P_SRAM": 3.0, "D_SRAM": 1.0,
        "P_Compute": 2.0, "D_Compute": 0.0, "Uncore_NoC_MC": 0.5,
    }
    scaled = _scaled_block_leakage(baseline, {"P_SRAM": 55.0, "D_SRAM": 52.0}, 0.01)
    assert scaled["P_SRAM"] == pytest.approx(3.15)
    assert scaled["D_SRAM"] == pytest.approx(1.02)
    for name in ("P_Compute", "D_Compute", "Uncore_NoC_MC"):
        assert scaled[name] == baseline[name]
    assert _scaled_block_leakage(baseline, {"P_SRAM": 55.0, "D_SRAM": 52.0}, 0.0) == baseline
    with pytest.raises(ValueError):
        _scaled_block_leakage(baseline, {"P_SRAM": 55.0, "D_SRAM": 52.0}, -0.01)


def test_p94_all_nine_points_converge_and_alpha_zero_reproduce_p84_p93() -> None:
    evidence = _evidence()
    p84 = json.loads(P84.read_text(encoding="utf-8"))
    p93 = json.loads(P93.read_text(encoding="utf-8"))
    assert len(evidence["results"]) == 9
    assert evidence["summary"]["point_count"] == 9
    assert evidence["summary"]["all_converged"] is True
    assert evidence["summary"]["points_below_85c"] == 9
    for row in evidence["results"]:
        assert row["iterations"][-1]["fixed_point"] is True
        source = next(item for item in p84["thermal"] if item["scenario"] == row["scenario"])
        common = next(
            item for item in p93["results"]
            if item["scenario"] == row["scenario"] and item["alpha_per_c_assumption"] == row["alpha_per_c_assumption"]
        )
        if row["alpha_per_c_assumption"] == 0:
            assert len(row["iterations"]) == 1
            assert row["final_average_power_w"] == source["average_power_w"]
            assert row["final_max_temperature_c"] == source["max_temperature_c"]
            assert row["power_change_w"] == 0
            assert row["temperature_change_c"] == 0
            assert row["power_delta_vs_p93_w"] == 0
            assert row["temperature_delta_vs_p93_c"] == 0
            assert row["final_average_power_w"] == common["final_average_power_w"]


def test_p94_fixed_point_block_power_identity_and_hotspot_artifacts_hold() -> None:
    evidence = _evidence()
    p84 = json.loads(P84.read_text(encoding="utf-8"))
    for row in evidence["results"]:
        source = next(item for item in p84["thermal"] if item["scenario"] == row["scenario"])
        final = row["iterations"][-1]
        point = ROOT / final["artifact_dir"]
        assert _block_temperatures(point) == final["block_temperatures"]
        temperatures = {
            name: values["average_c"] for name, values in final["block_temperatures"].items()
        }
        expected = _scaled_block_leakage(
            source["power_breakdown_w"], temperatures, row["alpha_per_c_assumption"]
        )
        assert final["power_breakdown_w"] == expected
        assert final["updated_power_breakdown_w"] == expected
        assert final["average_power_w"] == pytest.approx(sum(expected.values()))
        for name in source["power_breakdown_w"]:
            if name not in {"P_SRAM", "D_SRAM"}:
                assert final["power_breakdown_w"][name] == source["power_breakdown_w"][name]
        assert hashlib.sha256((point / "power.ptrace").read_bytes()).hexdigest() == final["power_sha256"]
        assert hashlib.sha256((point / "out.steady").read_bytes()).hexdigest() == final["steady_sha256"]
        assert "Simulation complete" in (point / "hotspot.log").read_text(encoding="utf-8")


def test_p94_scope_marks_area_proxy_and_assumptions_not_signoff() -> None:
    evidence = _evidence()
    assert "area-weighted average" in evidence["scope"]["temperature_proxy"]
    assert "not measured silicon parameters" in evidence["scope"]["coefficients"]
    assert "not transient DTM" in evidence["scope"]["coverage"]
    assert "proxy" in evidence["limitations"][0]
    assert "within-block leakage gradients" in evidence["limitations"][1]
    text = REPORT.read_text(encoding="utf-8")
    assert "均为敏感性假设，不是实测硅参数" in text
    assert "不是实测漏电、瞬态DTM或热签核" in text
    assert "不据此更新吞吐" in text
