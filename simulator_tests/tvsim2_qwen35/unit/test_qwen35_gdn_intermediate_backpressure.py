from __future__ import annotations

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    gate_qd_state_until_solve,
    schedule_bounded_intermediates,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule import (
    build_recurrence_graph,
    schedule,
)


def test_unbounded_job_slots_reproduce_p27_fifo() -> None:
    for lanes in (128, 256, 512):
        graph = build_recurrence_graph(lanes, row_latency=2)
        bounded = schedule_bounded_intermediates(graph, None, None)
        reference = schedule(graph, "fifo")
        assert bounded["makespan_cycles_per_gdn_layer"] == reference[
            "makespan_cycles_per_gdn_layer"
        ]
        assert bounded["sa_busy_cycles_per_gdn_layer"] == reference[
            "sa_busy_cycles_per_gdn_layer"
        ]
        assert bounded["vector_busy_cycles_per_gdn_layer"] == reference[
            "vector_busy_cycles_per_gdn_layer"
        ]


def test_one_job_slot_has_closed_capacity_and_expected_timing() -> None:
    expected = {128: 2894974, 256: 1772734, 512: 1219806}
    for lanes, makespan in expected.items():
        result = schedule_bounded_intermediates(
            build_recurrence_graph(lanes, row_latency=2), 1, 1
        )
        assert result["makespan_cycles_per_gdn_layer"] == makespan
        assert result["peak_jobs"] == 1
        assert result["qk_buffer_peak_tiles"] == 1
        assert result["scratch_peak_kib"] == 417 + 16
        assert result["scratch_peak_dedicated_bank_kib"] == 448 + 64
        assert result["job_live_peak_kib_including_staging"] == 417
        assert not result["job_live_exceeds_417kib"]


def test_two_jobs_and_two_qk_tiles_exceed_sp4_bank_budget() -> None:
    expected = {128: 2747394, 256: 1545018, 512: 1032986}
    for lanes, makespan in expected.items():
        result = schedule_bounded_intermediates(
            build_recurrence_graph(lanes, row_latency=2), 2, 2
        )
        assert result["makespan_cycles_per_gdn_layer"] == makespan
        assert result["peak_jobs"] == 2
        assert result["qk_buffer_peak_tiles"] == 2
        assert result["scratch_peak_kib"] == 866
        assert result["scratch_peak_copack_bank_kib"] == 896
        assert result["scratch_peak_dedicated_bank_kib"] == 960
        assert result["scratch_peak_dedicated_bank_kib"] > 832


def test_second_job_reduces_makespan_without_assuming_qk_monotonicity() -> None:
    for lanes in (128, 256, 512):
        graph = build_recurrence_graph(lanes, row_latency=2)
        one = schedule_bounded_intermediates(graph, 1, 1)
        two = schedule_bounded_intermediates(graph, 2, 1)
        assert two["makespan_cycles_per_gdn_layer"] < one[
            "makespan_cycles_per_gdn_layer"
        ]


def test_invalid_credit_capacities_are_rejected() -> None:
    graph = build_recurrence_graph(256, row_latency=2)
    with pytest.raises(ValueError, match="job capacity"):
        schedule_bounded_intermediates(graph, 0, 1)
    with pytest.raises(ValueError, match="QK capacity"):
        schedule_bounded_intermediates(graph, 1, 0)


def test_last_use_release_restores_two_jobs_within_sp4_without_cycle_cost() -> None:
    expected = {128: 2747394, 256: 1545018, 512: 1032986}
    for lanes, makespan in expected.items():
        result = schedule_bounded_intermediates(
            build_recurrence_graph(lanes, row_latency=2),
            2,
            2,
            input_policy="last_use",
            job_scratch_kib=321,
        )
        assert result["makespan_cycles_per_gdn_layer"] == makespan
        assert result["job_live_peak_kib_including_staging"] == 321
        assert result["scratch_peak_kib"] == 674
        assert result["scratch_peak_dedicated_bank_kib"] == 832
        assert not result["job_live_exceeds_static_candidate"]


def test_qd_gating_trades_cycles_for_smaller_live_set() -> None:
    expected = {128: 2747712, 256: 1626426, 512: 1114394}
    for lanes, makespan in expected.items():
        graph = gate_qd_state_until_solve(
            build_recurrence_graph(lanes, row_latency=2)
        )
        result = schedule_bounded_intermediates(
            graph,
            2,
            2,
            input_policy="last_use",
            job_scratch_kib=289,
        )
        assert result["makespan_cycles_per_gdn_layer"] == makespan
        assert result["job_live_peak_kib_including_staging"] == 289
        assert result["scratch_peak_kib"] == 610
        assert result["scratch_peak_dedicated_bank_kib"] == 704


def test_qd_gating_adds_exact_dependency_and_input_policy_is_checked() -> None:
    graph = build_recurrence_graph(256, row_latency=2)
    gated = gate_qd_state_until_solve(graph)
    for op in gated:
        if op["kind"] != "qd_state":
            continue
        solve = next(
            candidate for candidate in gated
            if candidate["kind"] == "solve"
            and candidate["name"].endswith(op["name"][op["name"].find("_h"):])
        )
        assert solve["id"] in op["deps"]
    with pytest.raises(ValueError, match="input policy"):
        schedule_bounded_intermediates(graph, 1, 1, input_policy="unknown")


def test_p32_port_models_preserve_capacity_and_match_measured_cycles() -> None:
    expected = {
        "1rw": {128: 3046782, 256: 2054340, 512: 1533894},
        "1r1w": {128: 2784698, 256: 1792098, 512: 1271890},
    }
    for port_model, by_lanes in expected.items():
        for lanes, makespan in by_lanes.items():
            result = schedule_bounded_intermediates(
                build_recurrence_graph(lanes, row_latency=2),
                2,
                2,
                input_policy="last_use",
                job_scratch_kib=321,
                port_model=port_model,
            )
            assert result["makespan_cycles_per_gdn_layer"] == makespan
            assert result["job_live_peak_kib_including_staging"] == 321
            assert result["scratch_peak_kib"] == 674
            assert result["scratch_peak_dedicated_bank_kib"] == 832
            assert result["sa_busy_cycles_per_gdn_layer"] == 1012224
            assert result["sa_qk_port_backpressure_cycles"] == 0
            assert result["vec_qk_port_backpressure_cycles"] == 0
            assert result["sa_state_port_backpressure_cycles"] == 0
            assert result["vec_state_port_backpressure_cycles"] == 0


def test_p32_unbounded_512_lane_case_exposes_shared_qk_port_stall() -> None:
    expected = {"1rw": 1264684, "1r1w": 1012736}
    for port_model, makespan in expected.items():
        result = schedule_bounded_intermediates(
            build_recurrence_graph(512, row_latency=2),
            None,
            None,
            input_policy="last_use",
            job_scratch_kib=321,
            port_model=port_model,
        )
        assert result["makespan_cycles_per_gdn_layer"] == makespan
        assert result["sa_qk_port_backpressure_cycles"] == 0
        assert result["vec_qk_port_backpressure_cycles"] == 24064
        assert result["sa_state_port_backpressure_cycles"] == 0
        assert result["vec_state_port_backpressure_cycles"] == 0


def test_p32_rejects_unknown_port_model() -> None:
    graph = build_recurrence_graph(256, row_latency=2)
    with pytest.raises(ValueError, match="port model"):
        schedule_bounded_intermediates(graph, 1, 1, port_model="2rw")
