from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import (
    SHARED_CAPACITY_BYTES,
    SHARED_USED_BYTES,
    add_shared_activation_stores,
    expected_shared_store_events,
    expected_shared_write_kib,
    shared_activation_contract,
)

ROOT = Path(__file__).resolve().parents[3]
P46 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_1rw/qwen35_dtree_1rw_v1.json"
P47 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_shared_activation/qwen35_shared_activation_v1.json"


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_p47_real_producers_have_exact_bytes_events_and_balanced_banks(batch: int) -> None:
    ops = build_dtree_partition_graph(
        batch=batch, history_tokens=1024, trees_per_core=2 * batch,
        core_count=1, activation_model="explicit",
    )
    old_read = sum(op.get("activation_transfer_kib", 0) for op in ops) * 1024
    ops = add_shared_activation_stores(ops, batch)
    contract = shared_activation_contract(ops)
    assert contract["read_bytes"] == old_read
    assert contract["write_bytes"] == expected_shared_write_kib(batch) * 1024
    assert contract["producer_store_events"] == expected_shared_store_events(batch)
    assert sum(contract["bank_read_bytes"].values()) == contract["read_bytes"]
    assert sum(contract["bank_write_bytes"].values()) == contract["write_bytes"]
    assert set(contract["bank_read_bytes"].values()) == {contract["read_bytes"] // 4}
    assert set(contract["bank_write_bytes"].values()) == {contract["write_bytes"] // 4}


def test_p47_address_map_is_bounded_and_stores_precede_reads() -> None:
    ops = build_dtree_partition_graph(batch=2, history_tokens=1024, core_count=2, activation_model="explicit")
    ops = add_shared_activation_stores(ops, 2)
    assert SHARED_USED_BYTES == 224 * 1024 < SHARED_CAPACITY_BYTES == 256 * 1024
    for op in ops:
        if op.get("activation_direction") == "write":
            address, size = op["shared_write_range"]
            assert address % 128 == 0 and address + size <= SHARED_USED_BYTES
        elif op.get("shared_read_ranges"):
            stores = [dep for dep in op["deps"] if ops[dep].get("activation_direction") == "write"]
            expected = sorted(tuple(ops[dep]["shared_write_range"]) for dep in stores)
            assert sorted(tuple(item) for item in op["shared_read_ranges"]) == expected


def test_p47_evidence_conserves_macs_dram_area_and_adds_exact_shared_traffic() -> None:
    old = {row["configuration"]: row for row in json.loads(P46.read_text(encoding="utf-8"))["results"]}
    evidence = json.loads(P47.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_shared_activation.v1"
    assert len(evidence["results"]) == 32
    for row in evidence["results"]:
        reference = old[row["configuration"]]
        shared = row["shared_activation"]
        batch = row["batch"]
        assert row["conservation"]["total_padded_macs"] == reference["conservation"]["total_padded_macs"]
        assert row["conservation"]["dram_total_bytes"] == reference["conservation"]["dram_total_bytes"]
        assert row["area"]["total_mm2"] == reference["area"]["total_mm2"]
        if row["activation_model"] == "explicit":
            assert shared["read_bytes"] == reference["conservation"]["noc_leaf_bytes"] - reference["conservation"]["dram_total_bytes"]
            assert shared["write_bytes"] == expected_shared_write_kib(batch) * 1024
        else:
            assert shared["total_bytes"] == 0
        extra = row["shared_activation_extra_dynamic_energy_total_j"]
        assert row["dynamic_energy_j"] == pytest.approx(reference["dynamic_energy_j"] + extra)


def test_p47_summary_matches_explicit_rows() -> None:
    evidence = json.loads(P47.read_text(encoding="utf-8"))
    for batch in (1, 2, 4, 8):
        rows = [row for row in evidence["results"] if row["batch"] == batch and row["activation_model"] == "explicit"]
        summary = evidence["summary"]["by_batch"][f"B{batch}"]
        for key, metric in (
            ("lowest_energy_configuration", "energy_per_batch_j"),
            ("best_active_edp_configuration", "edp_per_batch_j_s"),
            ("best_with_p8_idle_edp_configuration", "edp_per_batch_with_p8_idle_sram_leakage_j_s"),
        ):
            assert summary[key] == min(rows, key=lambda row: row[metric])["configuration"]


def test_p47_shared_read_and_write_use_one_serialized_transport() -> None:
    ops = []
    for core, direction in ((0, "read"), (1, "write")):
        ops.append({
            "id": core, "name": direction, "core": core, "engine": "dma",
            "kind": "activation_tile_input", "duration": 1, "deps": set(), "succs": [],
            "activation_transfer_kib": 1, "activation_direction": direction,
            "shared_bank_bytes": {"0": 1024},
        })
    result = schedule_dtree_partition(ops, core_count=2, port_model="1rw")
    assert result["makespan_cycles_per_gdn_layer"] == 8
    assert result["activation_noc_busy_cycles"] == 8
    assert result["shared_activation_read_bytes"] == 1024
    assert result["shared_activation_write_bytes"] == 1024
    assert result["shared_activation_bank_read_bytes"] == {"0": 1024}
    assert result["shared_activation_bank_write_bytes"] == {"0": 1024}
