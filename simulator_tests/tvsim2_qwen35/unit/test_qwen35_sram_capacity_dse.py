from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import build_qwen35_prefill_graph
from model_validation.runners.tvsim2_qwen35.qwen35_sram_capacity import (
    P_FULL_X_BANKS,
    apply_d_state_residency,
    apply_p_x_residency,
    d_state_cache_organization,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sram_capacity_dse/qwen35_sram_capacity_dse_v1.json"


@pytest.fixture(scope="module")
def prefill_graph():
    return build_qwen35_prefill_graph(
        vector_lanes=256,
        group_buffers=2,
        ffn_mode="full_h",
        lm_head_core_count=4,
        lm_head_active_batch=4,
    )


def test_p_full_x_capacity_threshold_and_graph_traffic(prefill_graph) -> None:
    assert P_FULL_X_BANKS == 123
    with pytest.raises(ValueError, match="at least 67"):
        apply_p_x_residency(prefill_graph, 66)
    for banks in (67, 122):
        transformed, policy = apply_p_x_residency(prefill_graph, banks)
        assert not policy["full_x_resident"]
        assert transformed == prefill_graph
    transformed, policy = apply_p_x_residency(prefill_graph, 123)
    assert policy["full_x_resident"]
    assert policy["eliminated_intermediate_x_loads_per_core"] == 31 * 8
    assert policy["eliminated_intermediate_x_stores_per_core"] == 31 * 8
    assert len(transformed) == len(prefill_graph)
    external_loads = [
        op for op in transformed if op["kind"] == "x_load" and op["external_transfer_kib"]
    ]
    external_stores = [
        op for op in transformed if op["kind"] == "x_store" and op["external_transfer_kib"]
    ]
    assert len(external_loads) == len(external_stores) == 8
    assert all(op["name"].startswith("L0_") for op in external_loads)
    assert all(op["name"].startswith("L31_") for op in external_stores)
    assert sum(op["external_transfer_kib"] for op in external_loads) == 8 * 512
    assert sum(op["external_transfer_kib"] for op in external_stores) == 8 * 512


def test_d_state_cache_capacity_has_real_per_layer_thresholds() -> None:
    expected = {
        4: [48, 81, 243, 437, 631, 793],
        8: [52, 85, 247, 441, 635, 797],
    }
    for cores, capacities in expected.items():
        rows = [d_state_cache_organization(cores, count) for count in (0, 1, 6, 12, 18, 24)]
        assert [row["total_banks"] for row in rows] == capacities
        assert all(row["private_required_kib"] <= row["private_banks"] * 64 for row in rows)
        assert all(later["total_banks"] > earlier["total_banks"] for earlier, later in zip(rows, rows[1:]))
        static = d_state_cache_organization(cores, 0, extra_static_banks=16)
        assert static["total_banks"] == rows[0]["total_banks"] + 16
        assert static["private_required_kib"] == rows[0]["private_required_kib"]
    with pytest.raises(ValueError, match="between zero and 24"):
        d_state_cache_organization(4, 25)


def test_d_state_residency_removes_only_selected_transfer_operations() -> None:
    graph = []
    for layer in (0, 4):
        for kind in ("gdn_state_read", "gdn_state_store"):
            graph.append({
                "id": len(graph),
                "name": f"L{layer}_State_b0_d0",
                "kind": kind,
                "external_transfer_kib": 536,
                "extra_port_traffic": [{"bank": 0, "read_kib": 64, "write_kib": 0}],
            })
    transformed, policy = apply_d_state_residency(graph, 1)
    assert policy["cached_layer_ids"] == [0]
    assert policy["eliminated_state_read_operations"] == 1
    assert policy["eliminated_state_store_operations"] == 1
    for original, current in zip(graph, transformed, strict=True):
        if original["name"].startswith("L0_"):
            assert current["external_transfer_kib"] == 0
            assert current["extra_port_traffic"] == []
        else:
            assert current == original
    unchanged, policy = apply_d_state_residency(graph, 0)
    assert unchanged == graph
    assert policy["cache_state"].startswith("warm")


@pytest.mark.skipif(not EVIDENCE.is_file(), reason="P65 evidence has not been generated")
def test_p65_event_coverage_traffic_conservation_and_static_labels() -> None:
    document = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert document["schema"] == "tvsim.qwen35_sram_capacity_dse.v1"
    assert len(document["p_prefill_results"]) == 7
    assert len(document["p_decode_results"]) == 2
    assert len(document["d_decode_results"]) == 14
    assert len(document["rejected_capacity_points"]) == 3
    p = document["p_prefill_results"]
    assert all(row["event"]["operation_count"] == p[0]["event"]["operation_count"] for row in p)
    for row in p:
        if 67 < row["sram_banks_per_core"] < 123 or row["sram_banks_per_core"] == 128:
            assert row["sensitivity_only"]
            assert "reused" in row["event_evidence"]
    baseline = next(row for row in p if row["sram_banks_per_core"] == 67)
    resident = next(row for row in p if row["sram_banks_per_core"] == 123)
    saved_per_core = 31 * 8 * 512 * 1024
    assert baseline["dram_read_bytes"] - resident["dram_read_bytes"] == 4 * saved_per_core
    assert baseline["dram_write_bytes"] - resident["dram_write_bytes"] == 4 * saved_per_core
    for decode in document["p_decode_results"]:
        assert decode["dram_total_bytes"] == document["p_decode_results"][0]["dram_total_bytes"]
        assert decode["cycles"] == document["p_decode_results"][0]["cycles"]


@pytest.mark.skipif(not EVIDENCE.is_file(), reason="P65 evidence has not been generated")
def test_p65_d_cache_scales_only_state_traffic_and_recomputes_energy() -> None:
    document = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    for cores in (4, 8):
        rows = [
            row for row in document["d_decode_results"]
            if row["d_cores"] == cores and row["extra_static_banks"] == 0
        ]
        baseline = rows[0]
        for row in rows:
            fraction = 1 - row["cached_gdn_layers"] / 24
            assert row["dram_state_read_bytes"] == pytest.approx(baseline["dram_state_read_bytes"] * fraction)
            assert row["event"]["dram_weight_bytes"] == baseline["event"]["dram_weight_bytes"]
            assert row["event"]["dram_kv_read_bytes"] == baseline["event"]["dram_kv_read_bytes"]
            assert row["mac_audit"] == baseline["mac_audit"]
            expected = row["dynamic_energy_j"] + row["energy"]["sram_leakage_energy_j"] + row["energy"]["dtree_leakage_energy_j"]
            assert row["energy_j"] == pytest.approx(expected)
            assert row["edp_j_s"] == pytest.approx(row["energy_j"] * row["energy"]["time_s"])
        static = next(
            row for row in document["d_decode_results"]
            if row["d_cores"] == cores and row["extra_static_banks"] == 16
        )
        assert static["sensitivity_only"]
        assert static["cycles"] == baseline["cycles"]
        assert static["dram_total_bytes"] == baseline["dram_total_bytes"]
        assert static["dynamic_energy_j"] == pytest.approx(baseline["dynamic_energy_j"])
        assert static["energy_j"] > baseline["energy_j"]
