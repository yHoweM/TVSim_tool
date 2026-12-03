from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    P8_IDLE_SRAM_BANKS,
    audited_d_area,
    dtree_sram_organization,
    evaluate_dtree_physical,
    load_physical_calibrations,
)

ROOT = Path(__file__).resolve().parents[3]
P44 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_partition/qwen35_dtree_partition_v1.json"
P45 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_physical/qwen35_dtree_physical_v1.json"


@pytest.mark.parametrize(
    ("cores", "private_banks", "total_banks"),
    [(1, 42, 46), (2, 42, 46), (4, 44, 48), (8, 48, 52)],
)
def test_p45_sram_capacity_is_partitioned_not_replicated(
    cores: int, private_banks: int, total_banks: int
) -> None:
    organization = dtree_sram_organization(cores, batch=8)
    assert organization["private_banks"] == private_banks
    assert organization["shared_activation_banks"] == 4
    assert organization["total_banks"] == total_banks
    assert organization["shared_activation_required_kib"] == 160
    assert organization["shared_activation_raw_read_bytes_per_cycle"] == 512
    assert organization["shared_activation_read_bytes_per_cycle"] == 256
    assert sum(core["gdn_heads"] for core in organization["per_core"]) == 32
    assert sum(core["kv_groups"] for core in organization["per_core"]) == 4
    assert sum(core["conv_history_kib"] for core in organization["per_core"]) == 24
    for core in organization["per_core"]:
        assert core["private_capacity_kib"] >= core["private_required_kib"]


def test_p45_d8_uneven_state_and_kv_ownership_is_explicit() -> None:
    organization = dtree_sram_organization(8, batch=8)
    assert [core["private_banks"] for core in organization["per_core"]] == [7, 7, 7, 7, 5, 5, 5, 5]
    assert [core["kv_groups"] for core in organization["per_core"]] == [1, 1, 1, 1, 0, 0, 0, 0]
    assert organization["per_core"][0]["private_required_kib"] == 446


def test_p45_replaces_only_old_sram_leakage_and_conserves_workload() -> None:
    calibrations = load_physical_calibrations(ROOT)
    source = json.loads(P44.read_text(encoding="utf-8"))
    for case in source["results"]:
        result = evaluate_dtree_physical(case, calibrations)
        old = case["energy_model"]
        time_s = case["modeled_decode_step_cycles"] / 500e6
        assert result["cycles"] == case["modeled_decode_step_cycles"]
        assert result["dynamic_energy_j"] == old["dynamic_energy_j"]
        assert result["conservation"]["dram_total_bytes"] == case["dram_total_bytes"]
        assert result["conservation"]["noc_leaf_bytes"] == case["noc_leaf_bytes"]
        assert result["conservation"]["total_padded_macs"] == case["mac_audit"]["independent"]["total"]
        expected_sram = result["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w * time_s
        expected_tree = case["core_count"] * case["trees_per_core"] * calibrations.dtree_leakage_w * time_s
        assert result["sram_leakage_energy_j"] == pytest.approx(expected_sram)
        assert result["dtree_leakage_energy_j"] == pytest.approx(expected_tree)
        assert result["energy_j"] == pytest.approx(old["dynamic_energy_j"] + expected_sram + expected_tree)
        assert result["p8_idle_sram_leakage_energy_j"] == pytest.approx(
            P8_IDLE_SRAM_BANKS * calibrations.sram_bank_leakage_w * time_s
        )


def test_p45_area_uses_traceable_asap7_and_bank_calibrations() -> None:
    calibrations = load_physical_calibrations(ROOT)
    area = audited_d_area(4, 16, 8, calibrations)
    parts = area["breakdown_mm2"]
    assert parts["sram"] == pytest.approx(48 * calibrations.sram_bank_area_mm2)
    assert parts["dtree"] == pytest.approx(64 * calibrations.dtree_area_mm2)
    assert parts["vector"] == pytest.approx(4 * calibrations.vector_area_mm2_per_core)
    assert parts["sfu"] == pytest.approx(4 * 128 * calibrations.sfu_area_mm2_per_pipeline)
    assert area["total_mm2"] == pytest.approx(sum(parts.values()))
    assert "excludes P cores" in area["scope"]
    assert calibrations.dtree_leakage_w == pytest.approx(5.423451967e-6)


def test_p45_evidence_conservation_rankings_and_pipeline_limitation() -> None:
    evidence = json.loads(P45.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_dtree_physical.v1"
    assert len(evidence["results"]) == 32
    assert evidence["timing_consistency"]["event_pipeline_cycles"] == 7
    assert evidence["timing_consistency"]["asap7_rtl_pipeline_cycles"] == 7
    assert evidence["timing_consistency"]["closed"]
    for batch in (1, 2, 4, 8):
        rows = [
            row for row in evidence["results"]
            if row["batch"] == batch and row["activation_model"] == "explicit"
        ]
        summary = evidence["summary"]["by_batch"][f"B{batch}"]
        expected = min(rows, key=lambda row: row["energy_per_batch_j"])
        assert summary["lowest_energy_configuration"] == expected["configuration"]
        expected = min(rows, key=lambda row: row["edp_per_batch_j_s"])
        assert summary["best_active_edp_configuration"] == expected["configuration"]
        expected = min(rows, key=lambda row: row["edp_per_batch_with_p8_idle_sram_leakage_j_s"])
        assert summary["best_with_p8_idle_edp_configuration"] == expected["configuration"]
        expected = min(rows, key=lambda row: row["area"]["total_mm2"])
        assert summary["smallest_area_configuration"] == expected["configuration"]


def test_p45_b8_explicit_revises_the_p44_edp_knee() -> None:
    evidence = json.loads(P45.read_text(encoding="utf-8"))
    summary = evidence["summary"]["by_batch"]["B8"]
    assert [name.split("_")[0] for name in summary["energy_ranking"]] == ["d4", "d2", "d8", "d1"]
    assert [name.split("_")[0] for name in summary["active_edp_ranking"]] == ["d8", "d4", "d2", "d1"]
    assert [name.split("_")[0] for name in summary["with_p8_idle_edp_ranking"]] == ["d8", "d4", "d2", "d1"]
    assert [name.split("_")[0] for name in summary["area_ranking"]] == ["d1", "d2", "d4", "d8"]
    rows = {
        row["core_count"]: row for row in evidence["results"]
        if row["batch"] == 8 and row["activation_model"] == "explicit"
    }
    assert rows[8]["area"]["total_mm2"] > 1.5 * rows[4]["area"]["total_mm2"]
    assert rows[8]["edp_per_batch_with_p8_idle_sram_leakage_j_s"] == pytest.approx(0.010663339838)
