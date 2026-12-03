from __future__ import annotations

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_input_path import (
    build_gdn_input_projection_graph,
)
from model_validation.runners.tvsim2_qwen35.gdn_weight_reuse import (
    apply_static_weight_residency,
    broadcast_traffic_kib,
    cache_physical_layout,
    external_traffic_kib,
    selected_weight_ids,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    schedule_bounded_intermediates,
)

BANDWIDTH = {"dram": 128, "noc": 256, "dma": 256}


def replay(ops, mode="1r1w", dram_bpc=128):
    external = dict(BANDWIDTH)
    external["dram"] = dram_bpc
    return schedule_bounded_intermediates(
        ops,
        2,
        2,
        input_policy="last_use",
        job_scratch_kib=321,
        port_model=mode,
        job_port_model=mode,
        job_bank_count=6,
        external_bytes_per_cycle=external,
    )


def test_p36_cache_priority_and_capacity_are_explicit() -> None:
    assert selected_weight_ids(1, "input_first") == (("q", 0, 0),)
    assert selected_weight_ids(1, "out_first") == (("out", -1, 0),)
    assert len(selected_weight_ids(128, "input_first")) == 128
    with pytest.raises(ValueError, match="cache tiles"):
        selected_weight_ids(129, "input_first")
    with pytest.raises(ValueError, match="priority"):
        selected_weight_ids(1, "random")
    assert cache_physical_layout(1, 4) == {
        "input_group_buffers": 1,
        "cache_tiles": 4,
        "base_banks": 64,
        "weight_cache_banks": 32,
        "weight_cache_capacity_kib": 2048,
        "total_banks": 96,
        "total_capacity_kib": 6144,
    }
    assert cache_physical_layout(2, 4)["total_banks"] == 98


def test_p36_cold_miss_then_seven_hits_without_mutating_p35_graph() -> None:
    base = build_gdn_input_projection_graph(256)
    cached = apply_static_weight_residency(base, 1, "input_first")
    base_q0 = next(op for op in base if op["name"] == "InProj_m0_g0_Q")
    cold = next(op for op in cached if op["name"] == "InProj_m0_g0_Q")
    warm = next(op for op in cached if op["name"] == "InProj_m1_g0_Q")
    assert "weight_cache_id" not in base_q0
    assert cold["weight_cache_hit"] is False
    assert cold["external_transfer_kib"] == 512
    assert cold["weight_refill"] is True
    assert warm["weight_cache_hit"] is True
    assert warm["external_transfer_kib"] == 0
    assert warm["weight_refill"] is False
    assert cold["weight_cache_banks"] == list(range(64, 72))
    cold_weight_ports = [p for p in cold["extra_port_traffic"] if p["reason"] == "weight_cache_port"]
    warm_weight_ports = [p for p in warm["extra_port_traffic"] if p["reason"] == "weight_cache_port"]
    assert len(cold_weight_ports) == len(warm_weight_ports) == 8
    assert all(p["read_kib"] == p["write_kib"] == 64 for p in cold_weight_ports)
    assert all(p["read_kib"] == 64 and p["write_kib"] == 0 for p in warm_weight_ports)
    assert external_traffic_kib(base)["total"] - external_traffic_kib(cached)["total"] == 7 * 512
    assert external_traffic_kib(cached)["cache_hits"] == 7
    assert external_traffic_kib(cached)["cache_cold_misses"] == 1


def test_p36_out_projection_uses_dedicated_cache_banks() -> None:
    cached = apply_static_weight_residency(
        build_gdn_input_projection_graph(256),
        1,
        "out_first",
    )
    cold = next(op for op in cached if op["name"] == "OutProj_m0_n0")
    warm = next(op for op in cached if op["name"] == "OutProj_m1_n0")
    assert cold["weight_cache_banks"] == list(range(64, 72))
    assert cold["weight_refill"] is True
    assert warm["weight_refill"] is False
    assert warm["external_transfer_kib"] == 0
    assert replay(cached)["makespan_cycles_per_gdn_layer"] == 6593904


def test_p36_broadcast_reduces_dram_but_not_noc_leaf_delivery() -> None:
    traffic = external_traffic_kib(build_gdn_input_projection_graph(256))
    broadcast = broadcast_traffic_kib(traffic)
    assert traffic == {
        "weight": 526336,
        "x_load": 4096,
        "total": 530432,
        "cache_hits": 0,
        "cache_cold_misses": 0,
    }
    assert broadcast == {
        "p_cores": 8,
        "unicast_dram": 4243456,
        "broadcast_dram": 559104,
        "broadcast_dram_saved": 3684352,
        "broadcast_dram_reduction_ratio": 4243456 / 559104,
        "unicast_noc_leaf": 4243456,
        "broadcast_noc_leaf": 4243456,
        "broadcast_weight_dram": 526336,
        "private_x_dram": 32768,
    }


def test_p36_residency_changes_1rw_but_not_64gbps_1r1w_makespan() -> None:
    base = build_gdn_input_projection_graph(256)
    cached = apply_static_weight_residency(base, 1)
    assert replay(base, "1r1w")["makespan_cycles_per_gdn_layer"] == 6593904
    assert replay(cached, "1r1w")["makespan_cycles_per_gdn_layer"] == 6593904
    assert replay(base, "1rw")["makespan_cycles_per_gdn_layer"] == 10828784
    assert replay(cached, "1rw")["makespan_cycles_per_gdn_layer"] == 10798048


def test_p36_equal_aggregate_bandwidth_exposes_ideal_broadcast_benefit() -> None:
    base = build_gdn_input_projection_graph(256)
    unicast = replay(base, dram_bpc=16)
    broadcast = replay(base, dram_bpc=128)
    assert unicast["makespan_cycles_per_gdn_layer"] == 36020096
    assert broadcast["makespan_cycles_per_gdn_layer"] == 6593904
