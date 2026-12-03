from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition

ROOT = Path(__file__).resolve().parents[3]
P45 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_physical/qwen35_dtree_physical_v1.json"
P46 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_1rw/qwen35_dtree_1rw_v1.json"


def _one_bank_op() -> list[dict]:
    return [{
        "id": 0,
        "name": "read_then_write",
        "core": 0,
        "engine": "vec",
        "kind": "vector_test",
        "duration": 1,
        "deps": set(),
        "succs": [],
        "extra_port_traffic": [{"bank": 0, "read_kib": 1, "write_kib": 1, "reason": "test"}],
    }]


def test_p46_1rw_serializes_read_and_write_on_one_bank() -> None:
    single = schedule_dtree_partition(_one_bank_op(), core_count=1, port_model="1rw")
    dual = schedule_dtree_partition(_one_bank_op(), core_count=1, port_model="1r1w")
    assert single["makespan_cycles_per_gdn_layer"] == 16
    assert dual["makespan_cycles_per_gdn_layer"] == 8
    assert single["port_model"] == "1rw"


def test_p46_evidence_is_port_aligned_and_conserves_traffic_and_area() -> None:
    old = {row["configuration"]: row for row in json.loads(P45.read_text(encoding="utf-8"))["results"]}
    evidence = json.loads(P46.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_dtree_1rw.v1"
    assert len(evidence["results"]) == 32
    for row in evidence["results"]:
        reference = old[row["configuration"]]
        assert row["port_alignment"] == {
            "event_local_banks": "1rw",
            "physical_sram_bank": "64kib_1024b_1RW",
            "closed": True,
        }
        assert row["conservation"]["dram_total_bytes"] == reference["conservation"]["dram_total_bytes"]
        assert row["conservation"]["noc_leaf_bytes"] == reference["conservation"]["noc_leaf_bytes"]
        assert row["conservation"]["total_padded_macs"] == reference["conservation"]["total_padded_macs"]
        assert row["dynamic_energy_j"] == reference["dynamic_energy_j"]
        assert row["area"]["total_mm2"] == reference["area"]["total_mm2"]
        assert row["cycles"] >= reference["cycles"]


def test_p46_summary_matches_rows_and_b8_1rw_replay() -> None:
    evidence = json.loads(P46.read_text(encoding="utf-8"))
    for batch in (1, 2, 4, 8):
        rows = [row for row in evidence["results"] if row["batch"] == batch and row["activation_model"] == "explicit"]
        summary = evidence["summary"]["by_batch"][f"B{batch}"]
        for summary_key, metric in (
            ("lowest_energy_configuration", "energy_per_batch_j"),
            ("best_active_edp_configuration", "edp_per_batch_j_s"),
            ("best_with_p8_idle_edp_configuration", "edp_per_batch_with_p8_idle_sram_leakage_j_s"),
            ("smallest_area_configuration", "area"),
        ):
            if metric == "area":
                expected = min(rows, key=lambda row: row["area"]["total_mm2"])
            else:
                expected = min(rows, key=lambda row: row[metric])
            assert summary[summary_key] == expected["configuration"]
    b8 = {
        row["core_count"]: row for row in evidence["results"]
        if row["batch"] == 8 and row["activation_model"] == "explicit"
    }
    assert {core: row["cycles"] for core, row in b8.items()} == {
        1: 154543993,
        2: 81190473,
        4: 74686377,
        8: 72435135,
    }
    assert b8[8]["comparison_vs_1r1w_p45"]["cycle_change_percent"] == pytest.approx(2.4813818055288595)
