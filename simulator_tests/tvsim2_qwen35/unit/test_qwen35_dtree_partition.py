from __future__ import annotations

from collections import Counter, deque

import pytest

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import (
    build_dtree_partition_graph,
    partition_traffic_contract,
)

KIB = 1024
MIB = KIB * KIB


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


def test_p44_dram_raw_transfer_overlaps_other_core_compute() -> None:
    ops = []
    for core in range(2):
        ops.append(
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
        )
    result = schedule_dtree_partition(ops, core_count=2, dram_bytes_per_cycle=128)
    assert result["makespan_cycles_per_gdn_layer"] == 108
    assert result["dram_busy_cycles"] == 16
    assert result["dram_weight_bytes"] == 2048


def test_p44_shared_activation_noc_is_explicit_and_serialized() -> None:
    ops = []
    for core in range(2):
        ops.append(
            {
                "id": core,
                "name": f"activation_d{core}",
                "core": core,
                "engine": "dma",
                "kind": "activation_tile_input",
                "duration": 1,
                "deps": set(),
                "succs": [],
                "activation_transfer_kib": 1,
            }
        )
    result = schedule_dtree_partition(ops, core_count=2, activation_bytes_per_cycle=256)
    assert result["makespan_cycles_per_gdn_layer"] == 8
    assert result["activation_noc_busy_cycles"] == 8
    assert result["noc_activation_bytes"] == 2048
    assert result["dram_total_bytes"] == 0


@pytest.mark.parametrize("cores", [1, 2, 4, 8])
def test_p44_partition_preserves_macs_weights_state_and_kv(cores: int) -> None:
    ops = build_dtree_partition_graph(
        batch=2,
        history_tokens=1024,
        trees_per_core=4,
        core_count=cores,
        activation_model="ideal",
    )
    _assert_acyclic(ops)
    measured = decode_macs_per_core(ops)
    expected = independent_dtree_macs(2, 1024)
    assert measured["total_padded"] == expected["total"]
    contract = partition_traffic_contract(ops)
    assert contract["body_weight_kib"] == 6598 * 1024
    assert contract["lm_head_weight_kib"] == 1940 * 512
    assert contract["gdn_state_read_kib"] == contract["gdn_state_write_kib"] == 24 * 2072 * 2
    assert contract["gqa_kv_read_kib"] == 16 * 1024 * 2
    counts = Counter(op["kind"] for op in ops)
    assert counts["decode_linear"] == 11160
    assert counts["lm_head"] == 1940
    assert counts["gdn_state_read"] == counts["gdn_state_store"] == 24 * 2 * cores


def test_p44_n_tiles_are_balanced_and_full_batch_without_reduction() -> None:
    ops = build_dtree_partition_graph(batch=8, core_count=4, activation_model="ideal")
    linear = Counter(op["core"] for op in ops if op["kind"] == "decode_linear")
    lm_head = Counter(op["core"] for op in ops if op["kind"] == "lm_head")
    assert set(linear.values()) == {11160 // 4}
    assert set(lm_head.values()) == {1940 // 4}
    assert all(op["gemm_m"] == 8 for op in ops if op["kind"] in {"decode_linear", "lm_head"})
    assert all(op["weight_consumer_bytes_per_cycle"] == 128 for op in ops if op["kind"] == "decode_linear")
    assert not any("partial_sum" in op["kind"] for op in ops)


def test_p44_explicit_activation_has_exact_full_batch_input_bytes() -> None:
    ideal = build_dtree_partition_graph(batch=8, core_count=4, activation_model="ideal")
    explicit = build_dtree_partition_graph(batch=8, core_count=4, activation_model="explicit")
    _assert_acyclic(explicit)
    assert len(explicit) == len(ideal) + 13100
    ideal_contract = partition_traffic_contract(ideal)
    contract = partition_traffic_contract(explicit)
    expected_kib = 8 * ((11160 - 1024 + 1940) * 4 + 1024 * 12)
    assert expected_kib == 484736
    assert contract["linear_activation_input_kib"] == expected_kib
    assert contract["noc_leaf_total_kib"] - ideal_contract["noc_leaf_total_kib"] == expected_kib
    for kind in ("body_weight_kib", "gdn_state_read_kib", "gqa_kv_read_kib"):
        assert contract[kind] == ideal_contract[kind]
    down = next(op for op in explicit if op["kind"] == "decode_linear" and op["projection"] == "ffn_down")
    transfer = explicit[next(iter(down["deps"]))]
    assert transfer["kind"] == "activation_tile_input"
    assert transfer["activation_transfer_kib"] == 8 * 12
    assert transfer["core"] == down["core"]


def test_p44_state_parts_have_explicit_batch_lifetime_and_head_ownership() -> None:
    ops = build_dtree_partition_graph(batch=2, core_count=4, activation_model="ideal")
    by_name = {op["name"]: op for op in ops}
    for core in range(4):
        load = by_name[f"L0_StateLoad_b1_d{core}"]
        previous_store = by_name[f"L0_StateStore_b0_d{core}"]
        assert previous_store["id"] in load["deps"]
        assert load["dtree_state_heads"] == list(range(core, 32, 4))
        assert load["external_transfer_kib"] == 8 * 64 + (24 if core == 0 else 0)
        for head in load["dtree_state_heads"]:
            decay = by_name[f"L0_StateDecay_h{head}_b1"]
            assert decay["core"] == core
            assert load["id"] in decay["deps"]


def test_p44_evidence_has_32_rows_and_conserved_external_traffic() -> None:
    import json
    from pathlib import Path

    evidence = json.loads(Path(
        "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_partition/qwen35_dtree_partition_v1.json"
    ).read_text())
    assert evidence["schema"] == "tvsim.qwen35_dtree_partition.v1"
    assert len(evidence["results"]) == 32
    for row in evidence["results"]:
        assert row["dram_weight_bytes"] == (6598 + 970) * MIB
        assert row["dram_state_read_bytes"] == 24 * 2072 * row["batch"] * KIB
        assert row["dram_kv_read_bytes"] == 16 * row["batch"] * MIB
        expected_activation = row["batch"] * 60592 * KIB
        assert row["noc_activation_bytes"] == (
            expected_activation if row["activation_model"] == "explicit" else 0
        )


def test_p44_b8_multi_d_recovers_cycles_but_d1_has_best_active_edp() -> None:
    import json
    from pathlib import Path

    evidence = json.loads(Path(
        "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_partition/qwen35_dtree_partition_v1.json"
    ).read_text())
    rows = {
        row["core_count"]: row
        for row in evidence["results"]
        if row["batch"] == 8 and row["activation_model"] == "explicit"
    }
    assert rows[8]["modeled_decode_step_cycles"] < rows[4]["modeled_decode_step_cycles"]
    assert rows[4]["modeled_decode_step_cycles"] < rows[2]["modeled_decode_step_cycles"]
    assert rows[2]["modeled_decode_step_cycles"] < rows[1]["modeled_decode_step_cycles"]
    assert rows[8]["p_only_comparison"]["speedup"] > 1
    assert rows[4]["p_only_comparison"]["speedup"] > 0.98
    best_active = min(rows.values(), key=lambda row: row["energy_model"]["edp_per_batch_j_s"])
    best_with_idle = min(
        rows.values(),
        key=lambda row: row["energy_model"]["edp_per_batch_with_p8_idle_sram_leakage_j_s"],
    )
    assert best_active["core_count"] == 1
    assert best_with_idle["core_count"] == 2
    for row in rows.values():
        assert row["partition_comparison"]["explicit_over_ideal_cycle_ratio"] < 1.05
