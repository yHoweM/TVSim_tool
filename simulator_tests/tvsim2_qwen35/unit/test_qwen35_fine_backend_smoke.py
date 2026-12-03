from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fine_backend_smoke/qwen35_fine_backend_smoke_v1.json"


def _ops() -> list[dict]:
    return [
        {
            "id": 0, "name": "transfer", "core": 0, "engine": "dma",
            "kind": "x_load", "duration": 1, "deps": set(), "succs": [1],
            "external_transfer_kib": 1, "external_direction": "read",
        },
        {
            "id": 1, "name": "consumer", "core": 0, "engine": "sa",
            "kind": "decode_linear", "duration": 1, "deps": {0}, "succs": [],
        },
    ]


def test_p69_completion_latency_changes_dependency_not_link_occupancy() -> None:
    baseline = schedule_dtree_partition(_ops(), core_count=1, dram_bytes_per_cycle=128)
    feedback = schedule_dtree_partition(
        _ops(), core_count=1, dram_bytes_per_cycle=128, noc_completion_latency_cycles=5
    )
    assert baseline["makespan_cycles_per_gdn_layer"] == 9
    assert feedback["makespan_cycles_per_gdn_layer"] == 14
    assert feedback["per_core"][0]["noc_leaf_busy_cycles"] == baseline["per_core"][0]["noc_leaf_busy_cycles"] == 8
    assert feedback["dram_total_bytes"] == baseline["dram_total_bytes"] == 1024


def test_p69_non_traffic_operation_does_not_receive_noc_latency() -> None:
    ops = [{
        "id": 0, "name": "compute", "core": 0, "engine": "sa",
        "kind": "decode_gdn_state_update", "duration": 7, "deps": set(), "succs": [],
    }]
    result = schedule_dtree_partition(ops, core_count=1, noc_completion_latency_cycles=100)
    assert result["makespan_cycles_per_gdn_layer"] == 7


def test_p69_rejects_negative_noc_latency() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        schedule_dtree_partition([], core_count=1, noc_completion_latency_cycles=-1)


def test_p69_evidence_conserves_traffic_and_reports_real_backends() -> None:
    if not EVIDENCE.is_file():
        pytest.skip("P69 evidence has not been generated")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    baseline = evidence["tvsim_feedback"]["baseline_event"]
    feedback = evidence["tvsim_feedback"]["feedback_event"]
    assert feedback["makespan_cycles_per_gdn_layer"] >= baseline["makespan_cycles_per_gdn_layer"]
    assert feedback["noc_completion_latency_cycles"] == evidence["tvsim_feedback"]["applied_completion_latency_cycles"]
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == baseline[key]
    assert len(evidence["booksim2"]["results"]) == 2
    assert all(row["packet_latency_average_cycles"] > 0 for row in evidence["booksim2"]["results"])
    ramulator = evidence["ramulator2"]
    assert ramulator["transaction_bytes"] == 32
    assert ramulator["completed_callbacks"] == ramulator["requests"] == 32
    assert ramulator["command_stats"]["num_read_reqs"] == 24
    assert ramulator["command_stats"]["num_write_reqs"] == 8
