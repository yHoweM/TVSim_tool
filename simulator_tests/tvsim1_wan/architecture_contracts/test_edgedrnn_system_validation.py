import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim1_wan.run_edgedrnn_system_validation import (
    _round_one_decimal,
    equation8_cycles,
)
from tvsim_core.targets.edgedrnn import (
    EdgeDRNNHardware,
    EdgeDRNNWorkload,
    run_edgedrnn_full_event,
)


ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / "model_validation/reference_data/edgedrnn_system_reference.json"


def _tiny_hardware(**overrides):
    values = {
        "delta_fifo_depth": 2,
        "weight_fifo_depth": 2,
    }
    values.update(overrides)
    return EdgeDRNNHardware(**values)


def test_full_event_microcase_has_one_event_per_physical_beat():
    workload = EdgeDRNNWorkload(
        layers=1,
        input_size=4,
        hidden_size=8,
        active_x_columns=2,
        active_h_columns=2,
    )
    result = run_edgedrnn_full_event(workload, _tiny_hardware(), trace_enabled=True)

    assert result["makespan_ps"] == 152_000
    assert result["events"] == {
        "scanned_elements": 12,
        "scanner_stall_ps": 0,
        "active_x_columns": 2,
        "active_h_columns": 2,
        "weight_bytes": 96,
        "weight_beats": 12,
        "completed_mac_beats": 12,
        "activation_cycles": 3,
        "feedback_control_cycles": 0,
        "input_restart_cycles": 0,
    }
    assert all(result["conservation"].values())
    kinds = result["kernel"]["trace_kind_counts"]
    assert kinds["bw_queue_complete"] == 12
    assert kinds["weight_beat_ready"] == 12
    assert kinds["complete"] == 12
    assert kinds["streaming_mac_complete"] == 12
    assert kinds["activation_cycle"] == 3


def test_delta_fifo_stalls_instead_of_hiding_active_columns():
    workload = EdgeDRNNWorkload(
        layers=1,
        input_size=8,
        hidden_size=8,
        active_x_columns=8,
        active_h_columns=8,
    )
    result = run_edgedrnn_full_event(
        workload,
        _tiny_hardware(delta_fifo_depth=1, weight_fifo_depth=1),
    )

    assert result["events"]["scanner_stall_ps"] == 120_000
    assert result["resources"]["max_delta_fifo_occupancy"] == 1
    assert result["events"]["weight_beats"] == 48
    assert all(result["conservation"].values())


def test_bandwidth_and_pe_sensitivity_follow_timed_resources():
    workload = EdgeDRNNWorkload(
        layers=1,
        input_size=4,
        hidden_size=8,
        active_x_columns=2,
        active_h_columns=2,
    )
    baseline = run_edgedrnn_full_event(workload, _tiny_hardware())
    half_bandwidth = run_edgedrnn_full_event(
        workload,
        _tiny_hardware(weight_bandwidth_bytes_per_second=500_000_000),
    )
    half_pe = run_edgedrnn_full_event(workload, _tiny_hardware(pe_count=4))

    assert baseline["makespan_ps"] == 152_000
    assert half_bandwidth["makespan_ps"] == 240_000
    assert half_bandwidth["resources"]["weight_port_busy_ps"] == 192_000
    assert half_pe["makespan_ps"] == 264_000
    assert half_pe["resources"]["mac_busy_ps"] == 192_000
    assert half_pe["resources"]["mac_queue_stalls"] > 0
    assert baseline["events"]["weight_bytes"] == half_bandwidth["events"]["weight_bytes"]
    assert baseline["events"]["weight_bytes"] == half_pe["events"]["weight_bytes"]


def test_all_published_equation8_estimates_are_reproduced():
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    hardware = reference["hardware"]
    input_size = reference["workload_contract"]["input_size"]
    for row in reference["bare_metal_measurements"]:
        cycles = equation8_cycles(row, input_size, hardware["pe_count"])
        latency_us = cycles * hardware["clock_period_ps"] / 1_000_000
        assert _round_one_decimal(latency_us) == pytest.approx(
            row["latency_estimated_us"]
        )


def test_representative_sparsity_uses_aggregate_integer_columns():
    workload = EdgeDRNNWorkload.from_sparsity_percent(
        layers=2,
        input_size=40,
        hidden_size=768,
        gamma_x_percent=87.0,
        gamma_h_percent=91.6,
    )

    assert workload.x_columns_per_timestep == 808
    assert workload.h_columns_per_timestep == 1536
    assert workload.active_x_columns == 105
    assert workload.active_h_columns == 129


def test_rtl_fsm_schedule_serializes_layers_and_input_restart():
    workload = EdgeDRNNWorkload(
        layers=2,
        input_size=8,
        hidden_size=16,
        active_x_columns=0,
        active_h_columns=0,
        timesteps=2,
        active_columns_by_layer_by_timestep=((16, 30), (16, 30)),
        schedule_contract="rtl_fsm",
    )
    result = run_edgedrnn_full_event(workload)

    assert result["timestep_makespans_ps"] == [322 * 8_000, 322 * 8_000]
    assert result["makespan_ps"] == (322 * 2 + 9) * 8_000
    assert result["events"]["weight_beats"] == 2 * (16 + 30) * 6
    assert result["events"]["activation_cycles"] == 2 * 2 * 16
    assert result["events"]["feedback_control_cycles"] == 2 * 8
    assert result["events"]["input_restart_cycles"] == 9
    exact_checks = [
        value
        for key, value in result["conservation"].items()
        if key.endswith("_exact") and value is not None
    ]
    assert all(exact_checks)
