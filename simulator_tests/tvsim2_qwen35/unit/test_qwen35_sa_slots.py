from __future__ import annotations

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import GraphBuilder, add_port


def two_independent_sa_ops():
    builder = GraphBuilder()
    builder.add("SA0", "sa", 10, "unit_sa")
    builder.add("SA1", "sa", 10, "unit_sa")
    return builder.ops


def test_two_sa_slots_run_independent_ops_in_parallel() -> None:
    single = schedule_global_gdn(two_independent_sa_ops(), core_count=1, sa_count=1)
    dual = schedule_global_gdn(two_independent_sa_ops(), core_count=1, sa_count=2)
    assert single["makespan_cycles_per_gdn_layer"] == 20
    assert dual["makespan_cycles_per_gdn_layer"] == 10
    assert dual["sa_count_per_core"] == 2
    assert dual["per_core"][0]["sa_busy_cycles"] == 20
    assert dual["operation_count"] == 2


def test_two_sa_slots_do_not_remove_shared_bank_backpressure() -> None:
    def graph():
        builder = GraphBuilder()
        for index in range(2):
            op_id = builder.add(f"SA{index}", "sa", 1, "unit_sa")
            add_port(builder.ops[op_id], 48, 16, 0, "weight_port")
        return builder.ops

    single = schedule_global_gdn(graph(), core_count=1, sa_count=1)
    dual = schedule_global_gdn(graph(), core_count=1, sa_count=2)
    assert single["makespan_cycles_per_gdn_layer"] == 256
    assert dual["makespan_cycles_per_gdn_layer"] == 256
    assert dual["per_core"][0]["sa_busy_cycles"] == 256


def test_broadcast_weight_is_not_duplicated_with_two_sa_slots() -> None:
    def graph():
        builder = GraphBuilder()
        op_id = builder.add(
            "Weight",
            "sa",
            128,
            "ffn_down",
            external_transfer_kib=16,
            external_direction="read",
            weight_k_dim=128,
        )
        add_port(builder.ops[op_id], 48, 16, 0, "weight_port")
        return builder.ops

    result = schedule_global_gdn(graph(), core_count=2, delivery="broadcast", sa_count=2)
    assert result["operation_count"] == 2
    assert result["shared_weight_operations"] == 1
    assert result["dram_weight_bytes"] == 16 * 1024
    assert result["noc_leaf_bytes"] == 2 * 16 * 1024
    assert result["sa_count_per_core"] == 2
    with pytest.raises(ValueError, match="SA count"):
        schedule_global_gdn(graph(), core_count=1, sa_count=3)
