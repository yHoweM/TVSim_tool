from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"


def test_p72_scheduler_collects_start_and_finish_without_changing_timing() -> None:
    ops = [{
        "id": 0, "name": "transfer", "core": 0, "engine": "dma",
        "kind": "x_load", "duration": 1, "deps": set(), "succs": [],
        "external_transfer_kib": 1, "external_direction": "read",
    }]
    baseline = schedule_dtree_partition(ops, core_count=1, dram_bytes_per_cycle=128)
    traced = schedule_dtree_partition(
        ops, core_count=1, dram_bytes_per_cycle=128, collect_trace=True
    )
    assert traced["makespan_cycles_per_gdn_layer"] == baseline["makespan_cycles_per_gdn_layer"] == 8
    assert traced["trace_events"] == [
        {
            "event": "start", "op_id": 0, "cycle": 0, "core": 0, "engine": "dma",
            "service_cycles": 8, "raw_transfer_cycles": 8, "leaf_occupancy_cycles": 8,
            "external_bytes": 1024, "activation_bytes": 0,
        },
        {"event": "finish", "op_id": 0, "cycle": 8, "core": 0, "engine": "dma"},
    ]
    assert baseline["trace_events"] == []


def test_p72_evidence_has_conserved_real_flow_trace() -> None:
    if not EVIDENCE.is_file():
        pytest.skip("P72 evidence has not been generated")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    flow_path = ROOT / evidence["flow_file"]
    flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
    assert len(flows) == evidence["flow_count"]
    assert hashlib.sha256(flow_path.read_bytes()).hexdigest() == evidence["flow_sha256"]
    assert sum(row["bytes"] for row in flows) == evidence["event_noc_leaf_bytes"]
    assert sum(row["packet_count_256B"] for row in flows) == evidence["total_packets_256B"]
    assert evidence["start_finish_event_count"] == 2 * evidence["operation_count"]
    for index, row in enumerate(flows):
        assert row["flow_id"] == f"f{index:08d}"
        assert row["source"] in range(18)
        assert row["destination"] in range(18)
        assert row["finish_cycle"] >= row["start_cycle"]
        assert row["packet_count_256B"] == (row["bytes"] + 255) // 256


def test_p72_flow_types_use_p71_endpoints() -> None:
    if not EVIDENCE.is_file():
        pytest.skip("P72 evidence has not been generated")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    flows = [json.loads(line) for line in (ROOT / evidence["flow_file"]).read_text(encoding="utf-8").splitlines()]
    for row in flows:
        if row["flow_type"] == "dram_read":
            assert row["source"] == 17
        elif row["flow_type"] == "dram_write":
            assert row["destination"] == 17
        elif row["flow_type"] == "shared_activation_read":
            assert row["source"] == 16
        else:
            assert row["flow_type"] == "shared_activation_write"
            assert row["destination"] == 16
    assert "not yet injected" in evidence["scope"]["status"]
