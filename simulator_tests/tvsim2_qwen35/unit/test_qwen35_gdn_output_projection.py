from __future__ import annotations

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_output_path import (
    OUT_PROJECTION_CYCLES,
    build_gdn_output_projection_graph,
    fixed_pool_layout,
    fused_yg_gate_cycles,
    out_staging_address,
    x_output_address,
    yg_address,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    gate_qd_state_until_solve,
    schedule_bounded_intermediates,
)


def run(lanes: int, mode: str, banks: int = 6, *, gated: bool = False):
    graph = build_gdn_output_projection_graph(lanes)
    if gated:
        graph = gate_qd_state_until_solve(graph)
    return schedule_bounded_intermediates(
        graph,
        2,
        2,
        input_policy="last_use",
        job_scratch_kib=321 if banks == 6 else 289,
        port_model=mode,
        job_port_model=mode,
        job_bank_count=banks,
    )


def test_p34_graph_has_complete_output_path_and_yg_reuse_dependencies() -> None:
    graph = build_gdn_output_projection_graph(256)
    assert len(graph) == 7936
    projections = [op for op in graph if op["kind"] == "out_projection"]
    residuals = [op for op in graph if op["kind"] == "out_residual"]
    assert len(projections) == len(residuals) == 8 * 32
    assert all(op["duration"] == OUT_PROJECTION_CYCLES for op in projections)
    assert len(projections[0]["deps"]) == 64
    assert residuals[0]["id"] in projections[2]["deps"]
    assert residuals[29]["id"] in projections[31]["deps"]

    output_adds = [op for op in graph if op["kind"] == "output_add"]
    assert len(output_adds) == 32 * 16
    assert all(op["fused_yg_gate"] for op in output_adds)
    assert output_adds[0]["duration"] == 32 + fused_yg_gate_cycles(256)
    previous_last_out = next(op for op in projections if op["name"] == "OutProj_m0_n31")
    for op in output_adds:
        if op["macroblock"] == 0:
            assert previous_last_out["id"] not in op["deps"]
        else:
            expected = next(
                candidate
                for candidate in projections
                if candidate["name"] == f"OutProj_m{op['macroblock'] - 1}_n31"
            )
            assert expected["id"] in op["deps"]


def test_p34_static_addresses_cover_yg_and_x_without_overlap() -> None:
    yg_addresses = {
        (address["bank"], address["offset_kib"]): address["size_kib"]
        for head in range(32)
        for chunk in (0, 1)
        for address in [yg_address(head, chunk)]
    }
    assert len(yg_addresses) == 64
    assert sum(yg_addresses.values()) == 512
    assert yg_address(0, 0) == yg_address(0, 2)
    assert len({(x_output_address(n)["bank"], x_output_address(n)["offset_kib"]) for n in range(32)}) == 32
    assert out_staging_address(0) == {"bank": 63, "offset_kib": 32, "size_kib": 16}
    assert out_staging_address(1) == {"bank": 63, "offset_kib": 48, "size_kib": 16}


def test_p34_six_bank_layout_closes_sp4_while_five_bank_has_headroom() -> None:
    six = fixed_pool_layout(6)
    five = fixed_pool_layout(5)
    assert six["bank_count"] == 64
    assert six["reserved_kib"] == 4096
    assert six["whole_bank_headroom_kib"] == 0
    assert five["bank_count"] == 62
    assert five["reserved_kib"] == 3968
    assert five["whole_bank_headroom_kib"] == 128
    with pytest.raises(ValueError, match="job bank count"):
        fixed_pool_layout(0)
    with pytest.raises(ValueError, match="Yg chunk"):
        yg_address(0, 16)


def test_p34_six_bank_full_output_path_matches_measured_cycles() -> None:
    expected = {
        "1rw": {128: 5198510, 256: 4052462, 512: 3535406},
        "1r1w": {128: 4820158, 256: 3625424, 512: 3101424},
    }
    for mode, by_lanes in expected.items():
        for lanes, makespan in by_lanes.items():
            result = run(lanes, mode)
            assert result["makespan_cycles_per_gdn_layer"] == makespan
            assert result["operation_count"] == 7936
            assert result["job_address"]["job_address_live_peak_kib"] == 321
            assert result["scratch_peak_dedicated_bank_kib"] == 832
            assert result["sa_job_bank_capacity_backpressure_cycles"] == 0
            assert result["vec_job_bank_capacity_backpressure_cycles"] == 0


def test_p34_shared_qk_out_bank_exposes_staging_port_backpressure() -> None:
    expected = {
        "1rw": {128: 964168, 256: 1017900, 512: 1017900},
        "1r1w": {128: 987450, 256: 987450, 512: 987450},
    }
    for mode, by_lanes in expected.items():
        for lanes, stall in by_lanes.items():
            result = run(lanes, mode)
            assert result["vec_out_staging_port_backpressure_cycles"] == stall
            assert result["sa_out_staging_port_backpressure_cycles"] == 0


def test_p34_five_bank_replay_deadlocks_even_with_qd_gating() -> None:
    for gated in (False, True):
        for mode in ("1rw", "1r1w"):
            with pytest.raises(RuntimeError, match="deadlock"):
                run(256, mode, banks=5, gated=gated)
