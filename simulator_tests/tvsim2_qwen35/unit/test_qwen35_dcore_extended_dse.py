from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import (
    build_dtree_partition_graph,
    partition_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import dtree_sram_organization

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"


def _assert_acyclic(ops: list[dict]) -> None:
    indegree = [len(op["deps"]) for op in ops]
    queue = deque(index for index, degree in enumerate(indegree) if degree == 0)
    visited = 0
    while queue:
        op_id = queue.popleft()
        visited += 1
        for succ in ops[op_id]["succs"]:
            indegree[succ] -= 1
            if indegree[succ] == 0:
                queue.append(succ)
    assert visited == len(ops)


@pytest.mark.parametrize(("cores", "private_banks", "total_banks"), [(12, 52, 56), (16, 56, 60)])
def test_p66_non_power_of_two_and_16d_sram_ownership(
    cores: int, private_banks: int, total_banks: int
) -> None:
    organization = dtree_sram_organization(cores, batch=8)
    assert organization["private_banks"] == private_banks
    assert organization["total_banks"] == total_banks
    assert sum(core["gdn_heads"] for core in organization["per_core"]) == 32
    assert sum(core["kv_groups"] for core in organization["per_core"]) == 4
    assert sum(core["conv_history_kib"] for core in organization["per_core"]) == 24
    assert all(
        core["private_capacity_kib"] >= core["private_required_kib"]
        for core in organization["per_core"]
    )


@pytest.mark.parametrize("cores", [12, 16])
def test_p66_extended_partition_conserves_work_and_traffic(cores: int) -> None:
    ops = build_dtree_partition_graph(
        batch=2,
        history_tokens=1024,
        trees_per_core=16,
        core_count=cores,
        activation_model="explicit",
    )
    _assert_acyclic(ops)
    assert decode_macs_per_core(ops)["total_padded"] == independent_dtree_macs(2, 1024)["total"]
    contract = partition_traffic_contract(ops)
    assert contract["body_weight_kib"] == 6598 * 1024
    assert contract["lm_head_weight_kib"] == 1940 * 512
    assert contract["gdn_state_read_kib"] == contract["gdn_state_write_kib"] == 24 * 2072 * 2
    assert contract["gqa_kv_read_kib"] == 16 * 1024 * 2
    counts = Counter(op["kind"] for op in ops)
    assert counts["gdn_state_read"] == counts["gdn_state_store"] == 24 * 2 * cores


@pytest.mark.parametrize("cores", [12, 16])
def test_p66_scheduler_accepts_extended_core_counts(cores: int) -> None:
    ops = [
        {
            "id": core,
            "name": f"weight_d{core}",
            "core": core,
            "engine": "sa",
            "kind": "decode_linear",
            "duration": 100,
            "deps": set(),
            "succs": [],
            "external_transfer_kib": 1,
            "external_direction": "read",
            "weight_consumer_bytes_per_cycle": 128,
            "weight_k_dim": 64,
        }
        for core in range(cores)
    ]
    result = schedule_dtree_partition(ops, core_count=cores, dram_bytes_per_cycle=128)
    assert result["core_count"] == cores
    assert result["operation_count"] == cores
    assert result["dram_weight_bytes"] == cores * 1024


def test_p66_evidence_grid_validation_and_reproduction() -> None:
    if not EVIDENCE.is_file():
        pytest.skip("P66 evidence has not been generated")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_dcore_extended_dse.v1"
    assert set(evidence["new_anchors"]) == {"d12", "d16"}
    assert all(len(rows) == 17 for rows in evidence["new_anchors"].values())
    assert len(evidence["validation"]) == 4
    assert len(evidence["single_request"]["results"]) == 24
    assert len(evidence["scenarios"]) == 3
    assert all(len(scenario["results"]) == 8 for scenario in evidence["scenarios"])
    assert {
        row["d_cores"] for row in evidence["single_request"]["results"]
    } == {4, 8, 12, 16}
    assert all(row["trees_per_d_core"] == 16 for row in evidence["single_request"]["results"])
    assert len(evidence["p62_d8t16_reproduction"]) == 6
    for row in evidence["p62_d8t16_reproduction"]:
        assert abs(row["cycle_error_percent"]) < 1e-9
        assert abs(row["energy_error_percent"]) < 1e-9
