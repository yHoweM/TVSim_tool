from __future__ import annotations

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_input_path import (
    BA_PROJECTION_CYCLES,
    INPUT_PROJECTION_CYCLES,
    build_gdn_input_projection_graph,
    input_projection_address,
    input_projection_pool_layout,
    input_projection_traffic_kib,
    old_serialized_gdn_cycles_per_layer,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    schedule_bounded_intermediates,
)

BANDWIDTH = {"dram": 128, "noc": 256, "dma": 256}


def run(lanes: int, mode: str, group_buffers: int):
    return schedule_bounded_intermediates(
        build_gdn_input_projection_graph(lanes, group_buffers=group_buffers),
        2,
        2,
        input_policy="last_use",
        job_scratch_kib=321,
        port_model=mode,
        job_port_model=mode,
        job_bank_count=6,
        external_bytes_per_cycle=BANDWIDTH,
    )


def test_p35_graph_has_all_linear_projections_and_external_streams() -> None:
    graph = build_gdn_input_projection_graph(256)
    by_name = {op["name"]: op for op in graph}
    assert len(graph) == 8720
    assert sum(op["kind"] == "x_load" for op in graph) == 8
    assert sum(op["kind"] == "ba_projection" for op in graph) == 8
    assert sum(op["kind"] == "input_projection" for op in graph) == 8 * 16 * 6
    assert all(op["duration"] == INPUT_PROJECTION_CYCLES for op in graph if op["kind"] == "input_projection")
    assert all(op["duration"] == BA_PROJECTION_CYCLES for op in graph if op["kind"] == "ba_projection")
    assert all(op["external_transfer_kib"] == 512 for op in graph if op["kind"] == "out_projection")
    assert all(op["weight_refill"] for op in graph if op["kind"] == "out_projection")

    qk = by_name["QK_g0_c0"]
    assert {graph[dep]["name"] for dep in qk["deps"]} == {
        "InProj_m0_g0_Q",
        "InProj_m0_g0_K",
    }
    kv = by_name["KVscale_h0_c0"]
    assert {graph[dep]["name"] for dep in kv["deps"]} == {
        "BAProj_m0",
        "InProj_m0_g0_V0",
    }
    output = by_name["OutputAdd_h0_c0"]
    assert by_name["InProj_m0_g0_Z0"]["id"] in output["deps"]
    for tile in range(32):
        assert by_name[f"OutResidual_m0_n{tile}"]["id"] in by_name["XLoad_m1"]["deps"]


def test_p35_group_buffer_reuse_dependencies_match_slot_count() -> None:
    single = build_gdn_input_projection_graph(256, group_buffers=1)
    single_by_name = {op["name"]: op for op in single}
    single_next = single_by_name["InProj_m0_g1_Q"]
    assert {
        single[dep]["name"]
        for dep in single_next["deps"]
        if single[dep]["kind"] == "output_add"
    } == {"OutputAdd_h0_c0", "OutputAdd_h0_c1", "OutputAdd_h1_c0", "OutputAdd_h1_c1"}

    dual = build_gdn_input_projection_graph(256, group_buffers=2)
    dual_by_name = {op["name"]: op for op in dual}
    assert not any(dual[dep]["kind"] == "output_add" for dep in dual_by_name["InProj_m0_g1_Q"]["deps"])
    assert sum(dual[dep]["kind"] == "output_add" for dep in dual_by_name["InProj_m0_g2_Q"]["deps"]) == 4
    with pytest.raises(ValueError, match="group buffers"):
        build_gdn_input_projection_graph(256, group_buffers=3)


def test_p35_input_addresses_and_physical_capacity_are_explicit() -> None:
    assert input_projection_address("q", 0, 0) == {"bank": 49, "offset_kib": 0, "size_kib": 16}
    assert input_projection_address("v", 1, 0) == {"bank": 49, "offset_kib": 48, "size_kib": 16}
    assert input_projection_address("z", 1, 0) == {"bank": 50, "offset_kib": 16, "size_kib": 16}
    assert input_projection_address("q", 0, 1)["bank"] == 64
    assert input_projection_address("z", 1, 1)["bank"] == 65
    single = input_projection_pool_layout(1)
    dual = input_projection_pool_layout(2)
    assert single["bank_count"] == 64
    assert single["sp4_physical_feasible"]
    assert dual["bank_count"] == 66
    assert dual["total_capacity_kib"] == 4224
    assert not dual["sp4_physical_feasible"]


def test_p35_external_traffic_and_replaced_macro_accounting() -> None:
    traffic = input_projection_traffic_kib()
    assert traffic == {
        "qkvz_weight": 393216,
        "ba_weight": 2048,
        "out_weight": 131072,
        "x_load": 4096,
        "weight_total": 526336,
        "dram_noc_total": 530432,
    }
    assert traffic["dram_noc_total"] == 518 * 1024
    replaced = old_serialized_gdn_cycles_per_layer()
    assert replaced == {
        "recurrent": 878592,
        "input_projection": 3375088,
        "out_projection": 1113600,
    }


def test_p35_weight_stream_is_bank_limited_for_1rw_but_hidden_for_1r1w() -> None:
    def one_weight_op(mode: str) -> int:
        ops = [
            {
                "id": 0,
                "name": "WeightStream",
                "engine": "sa",
                "duration": INPUT_PROJECTION_CYCLES,
                "kind": "input_projection",
                "deps": set(),
                "succs": [],
                "external": True,
                "external_transfer_kib": 512,
                "extra_port_traffic": [
                    {"bank": 48, "read_kib": 512, "write_kib": 512, "reason": "weight_port"}
                ],
            },
            {
                "id": 1,
                "name": "VectorDummy",
                "engine": "vec",
                "duration": 1,
                "kind": "external_vector",
                "deps": set(),
                "succs": [],
                "external": True,
            },
        ]
        return schedule_bounded_intermediates(
            ops,
            None,
            None,
            port_model=mode,
            external_bytes_per_cycle=BANDWIDTH,
        )["makespan_cycles_per_gdn_layer"]

    assert one_weight_op("1rw") == 8192
    assert one_weight_op("1r1w") == INPUT_PROJECTION_CYCLES


def test_p35_single_and_dual_group_replay_and_k_last_use_are_closed() -> None:
    single = run(256, "1r1w", 1)
    dual = run(256, "1r1w", 2)
    assert single["makespan_cycles_per_gdn_layer"] == 6593904
    assert dual["makespan_cycles_per_gdn_layer"] == 5725704
    assert single["operation_count"] == dual["operation_count"] == 8720
    assert single["job_address"]["job_address_live_peak_kib"] == 321
    assert dual["job_address"]["job_address_live_peak_kib"] == 321
    assert single["external_resource_busy_cycles"] == {
        "dram": 4521456,
        "noc": 4521456,
        "dma": 4521456,
    }


def test_p35_same_bank_input_slices_are_charged_as_one_combined_port_stream() -> None:
    ops = [
        {
            "id": 0,
            "name": "ReadQAndK",
            "engine": "sa",
            "duration": 1,
            "kind": "external_vector",
            "deps": set(),
            "succs": [],
            "external": True,
            "extra_port_traffic": [
                {"bank": 49, "read_kib": 8, "write_kib": 0, "reason": "input_group_port"},
                {"bank": 49, "read_kib": 8, "write_kib": 0, "reason": "input_group_port"},
            ],
        },
        {
            "id": 1,
            "name": "VectorDummy",
            "engine": "vec",
            "duration": 1,
            "kind": "external_vector",
            "deps": set(),
            "succs": [],
            "external": True,
        },
    ]
    result = schedule_bounded_intermediates(
        ops,
        None,
        None,
        port_model="1r1w",
    )
    assert result["makespan_cycles_per_gdn_layer"] == 128
