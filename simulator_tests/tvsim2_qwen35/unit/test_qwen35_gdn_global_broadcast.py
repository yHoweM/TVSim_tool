from __future__ import annotations

from functools import lru_cache

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.gdn_input_path import build_gdn_input_projection_graph
from model_validation.runners.tvsim2_qwen35.gdn_weight_reuse import apply_static_weight_residency

MIB = 1024 * 1024


@lru_cache(maxsize=None)
def global_result(
    delivery: str = "broadcast",
    cores: int = 8,
    dram_bpc: int = 128,
    fifo_kib: int = 32,
    groups: int = 1,
):
    return schedule_global_gdn(
        build_gdn_input_projection_graph(256, group_buffers=groups),
        core_count=cores,
        delivery=delivery,
        dram_bytes_per_cycle=dram_bpc,
        leaf_fifo_kib=fifo_kib,
        dram_arbitration="round_robin",
    )


def test_p37_single_core_global_scheduler_reproduces_p35_exactly() -> None:
    single = global_result(cores=1, groups=1)
    dual = global_result(cores=1, groups=2)
    assert single["makespan_cycles_per_gdn_layer"] == 6593904
    assert dual["makespan_cycles_per_gdn_layer"] == 5725704
    assert single["dram_total_bytes"] == 518 * MIB
    assert single["noc_leaf_bytes"] == 518 * MIB
    assert single["shared_weight_operations"] == 1032
    assert single["per_core"][0]["job_address_live_peak_kib"] == 321


def test_p37_8p_broadcast_has_global_traffic_and_synced_completion() -> None:
    result = global_result()
    assert result["makespan_cycles_per_gdn_layer"] == 6823280
    assert result["operation_count"] == 8 * 8720
    assert result["dram_total_bytes"] == 546 * MIB
    assert result["noc_leaf_bytes"] == 8 * 518 * MIB
    assert result["shared_weight_operations"] == 1032
    assert result["unicast_weight_operations"] == 0
    assert result["dram_arbitration"] == "round_robin"
    assert {core["completion_cycle"] for core in result["per_core"]} == {6823280}
    assert result["stall_cycles_total"]["sa_broadcast_sync"] == 917504


def test_p37_round_robin_unicast_is_fair_and_broadcast_retains_global_gain() -> None:
    unicast = global_result(delivery="unicast")
    broadcast = global_result()
    completions = [core["completion_cycle"] for core in unicast["per_core"]]
    assert unicast["makespan_cycles_per_gdn_layer"] == 36171776
    assert unicast["dram_total_bytes"] == 4144 * MIB
    assert unicast["noc_leaf_bytes"] == 4144 * MIB
    assert unicast["unicast_weight_operations"] == 8256
    assert max(completions) - min(completions) == 30450
    assert max(completions) - min(completions) < unicast["makespan_cycles_per_gdn_layer"] * 0.001
    assert unicast["makespan_cycles_per_gdn_layer"] / broadcast["makespan_cycles_per_gdn_layer"] == pytest.approx(5.301229907)


def test_p37_leaf_fifo_needs_two_slots_and_more_than_two_does_not_help() -> None:
    fifo16 = global_result(fifo_kib=16)
    fifo32 = global_result(fifo_kib=32)
    fifo64 = global_result(fifo_kib=64)
    assert fifo16["makespan_cycles_per_gdn_layer"] > fifo32["makespan_cycles_per_gdn_layer"]
    assert fifo64["makespan_cycles_per_gdn_layer"] == fifo32["makespan_cycles_per_gdn_layer"]
    assert fifo16["fifo_throttle_cycles"] > fifo32["fifo_throttle_cycles"]
    assert fifo16["dram_total_bytes"] == fifo32["dram_total_bytes"] == fifo64["dram_total_bytes"]


def test_p37_active_core_scaling_preserves_weight_and_private_x_accounting() -> None:
    expected_mib = {1: 518, 2: 522, 4: 530, 8: 546}
    for cores, dram_mib in expected_mib.items():
        result = global_result(cores=cores)
        assert result["dram_total_bytes"] == dram_mib * MIB
        assert result["noc_leaf_bytes"] == cores * 518 * MIB
        assert result["shared_weight_operations"] == 1032
        assert len(result["per_core"]) == cores


def test_p37_rejects_resident_weight_hits_in_nonresident_global_contract() -> None:
    graph = apply_static_weight_residency(build_gdn_input_projection_graph(256), 1)
    with pytest.raises(ValueError, match="non-resident"):
        schedule_global_gdn(graph, core_count=1)
