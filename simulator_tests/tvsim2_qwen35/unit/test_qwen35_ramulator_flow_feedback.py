from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback import build_request_trace, select_flows

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_ramulator_flow_feedback/qwen35_ramulator_flow_feedback_v1.json"
P72 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P75 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_p75_request_trace_has_exact_bytes_addresses_channels_and_pacing() -> None:
    evidence = _evidence()
    p72 = json.loads(P72.read_text(encoding="utf-8"))
    flows = _rows(ROOT / p72["flow_file"])
    selected = select_flows(flows)
    expected = build_request_trace(selected)
    request_path = ROOT / evidence["request_file"]
    requests = _rows(request_path)
    assert requests == expected
    assert len(requests) == evidence["request_count"] == 192
    assert hashlib.sha256(request_path.read_bytes()).hexdigest() == evidence["request_sha256"]
    assert sum(row["size_bytes"] for row in requests) == sum(flow["bytes"] for flow in selected) == 6144
    for flow in selected:
        rows = [row for row in requests if row["flow_id"] == flow["flow_id"]]
        assert len(rows) == flow["bytes"] // 32
        for index, row in enumerate(rows):
            assert row["address"] % 32 == 0
            assert row["channel"] == (row["address"] // 32) % 5
            assert row["issue_cycle"] == flow["start_cycle"] + index // 4


def test_p75_real_ramulator_completes_every_request_and_conserves_commands() -> None:
    evidence = _evidence()
    completion_path = ROOT / evidence["completion_file"]
    completions = _rows(completion_path)
    assert len(completions) == 192
    assert hashlib.sha256(completion_path.read_bytes()).hexdigest() == evidence["completion_sha256"]
    assert {row["request_id"] for row in completions} == {row["request_id"] for row in _rows(ROOT / evidence["request_file"])}
    assert evidence["ramulator"]["queue_retries"] == 0
    channels = evidence["ramulator"]["per_channel"]
    assert len(channels) == 5
    assert sum(row["command_stats"]["num_read_reqs"] for row in channels) == 128
    assert sum(row["command_stats"]["num_write_reqs"] for row in channels) == 64
    read = evidence["flows"][0]
    assert read["read_latency_memory_cycles_min"] == 36
    assert read["read_latency_memory_cycles_mean"] == 48.0
    assert read["read_latency_memory_cycles_max"] == 62


def test_p75_feedback_uses_real_per_flow_completion_delays() -> None:
    evidence = _evidence()
    feedback = evidence["tvsim_feedback"]
    expected = {row["op_id"]: row["extra_completion_delay_cycles"] for row in evidence["flows"]}
    assert feedback["delays_by_op"] == {"0": 37, "9555": 25}
    assert feedback["delays_by_op"] == {str(key): value for key, value in expected.items()}
    assert feedback["cycle_change"] == 37
    assert feedback["feedback_cycles"] == 71940070
    event = feedback["event"]
    assert event["external_completion_latency_by_op"] == feedback["delays_by_op"]
    assert event["dram_total_bytes"] == 8886845440
    assert event["noc_leaf_bytes"] == 9389539328
    assert event["operation_count"] == 180015


def test_p75_external_delay_scheduler_contract() -> None:
    ops = [{
        "id": 0, "name": "transfer", "core": 0, "engine": "dma",
        "kind": "x_load", "duration": 1, "deps": set(), "succs": [],
        "external_transfer_kib": 1, "external_direction": "read",
    }]
    result = schedule_dtree_partition(
        ops, core_count=1, dram_bytes_per_cycle=128,
        external_completion_latency_by_op={0: 5},
    )
    assert result["makespan_cycles_per_gdn_layer"] == 13
    assert result["external_completion_latency_by_op"] == {0: 5}
    with pytest.raises(ValueError, match="external completion"):
        schedule_dtree_partition(ops, core_count=1, external_completion_latency_by_op={0: -1})


def test_p75_scope_preserves_address_and_coverage_limits() -> None:
    evidence = _evidence()
    assert "not a final tensor map" in evidence["scope"]["address_layout"]
    assert "no joint NoC or iterative reinjection" in evidence["scope"]["feedback"]
    assert "192 requests" in evidence["limitations"][0]
