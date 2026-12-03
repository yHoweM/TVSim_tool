from __future__ import annotations

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    schedule_bounded_intermediates,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule import (
    build_recurrence_graph,
)


def run(lanes: int, shared: str, job: str, banks: int = 6):
    return schedule_bounded_intermediates(
        build_recurrence_graph(lanes, row_latency=2),
        2,
        2,
        input_policy="last_use",
        job_scratch_kib=321 if banks == 6 else 289,
        port_model=shared,
        job_port_model=job,
        job_bank_count=banks,
    )


def assert_valid_peak_map(result) -> None:
    address = result["job_address"]
    mapping = address["job_address_peak_map"]
    assert sum(item["size_kib"] for item in mapping) == address[
        "job_address_live_peak_kib"
    ]
    for index, item in enumerate(mapping):
        assert 0 <= item["bank"] < address["job_bank_count"]
        assert item["offset_kib"] + item["size_kib"] <= 64
        for other in mapping[index + 1 :]:
            if item["bank"] != other["bank"]:
                continue
            assert (
                item["offset_kib"] + item["size_kib"] <= other["offset_kib"]
                or other["offset_kib"] + other["size_kib"] <= item["offset_kib"]
            )


def test_p33_address_audit_reproduces_p31_and_proves_nonoverlap() -> None:
    expected = {128: 2747394, 256: 1545018, 512: 1032986}
    for lanes, makespan in expected.items():
        result = run(lanes, "off", "audit")
        assert result["makespan_cycles_per_gdn_layer"] == makespan
        assert result["job_address"]["job_address_live_peak_kib"] == 321
        assert result["scratch_peak_dedicated_bank_kib"] == 832
        assert_valid_peak_map(result)


def test_p33_full_job_ports_match_measured_cycles() -> None:
    expected = {
        "1rw": {128: 3930372, 256: 2898180, 512: 2390276},
        "1r1w": {128: 3506814, 256: 2474622, 512: 1966718},
    }
    for mode, by_lanes in expected.items():
        for lanes, makespan in by_lanes.items():
            result = run(lanes, mode, mode)
            assert result["makespan_cycles_per_gdn_layer"] == makespan
            assert result["job_address"]["job_address_live_peak_kib"] == 289
            assert result["scratch_peak_dedicated_bank_kib"] == 832
            assert result["sa_busy_cycles_per_gdn_layer"] == 1113600
            assert result["sa_job_bank_capacity_backpressure_cycles"] == 0
            assert result["vec_job_bank_capacity_backpressure_cycles"] == 0
            assert_valid_peak_map(result)


def test_p33_five_job_banks_preserve_cycles_and_release_128_kib() -> None:
    expected = {
        "1rw": {128: 3930372, 256: 2898180, 512: 2390276},
        "1r1w": {128: 3506814, 256: 2474622, 512: 1966718},
    }
    for mode, by_lanes in expected.items():
        for lanes, makespan in by_lanes.items():
            six = run(lanes, mode, mode, banks=6)
            five = run(lanes, mode, mode, banks=5)
            assert five["makespan_cycles_per_gdn_layer"] == makespan
            assert five["makespan_cycles_per_gdn_layer"] == six[
                "makespan_cycles_per_gdn_layer"
            ]
            assert five["scratch_peak_kib"] == 610
            assert five["scratch_peak_dedicated_bank_kib"] == 704
            assert five["job_address"]["job_bank_count"] == 5
            assert five["job_address"]["job_address_live_peak_kib"] == 289
            assert five["sa_job_bank_capacity_backpressure_cycles"] == 0
            assert five["vec_job_bank_capacity_backpressure_cycles"] == 0
            assert_valid_peak_map(five)


def test_p33_rejects_invalid_job_port_and_bank_count() -> None:
    graph = build_recurrence_graph(256, row_latency=2)
    with pytest.raises(ValueError, match="job port model"):
        schedule_bounded_intermediates(graph, 1, 1, job_port_model="2rw")
    with pytest.raises(ValueError, match="job bank count"):
        schedule_bounded_intermediates(
            graph,
            1,
            1,
            job_port_model="1rw",
            job_bank_count=0,
        )
