from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.run_qwen35_chunked_causal_fixed_point import (
    _chunks,
    _physical_read_chunks,
    _schedule,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import (
    _export_flows,
    _graph,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_chunked_causal_fixed_point/qwen35_chunked_causal_fixed_point_v1.json"
P87 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/qwen35_fulltrace_causal_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p90_Qwen35_2KiB分块因果流水闭环_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P90 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p90_joint_delay_composes_without_changing_traffic() -> None:
    op = {
        "id": 0, "name": "external", "kind": "x_load", "engine": "dma",
        "deps": [], "succs": [], "duration": 1, "external": True,
        "external_transfer_kib": 1, "external_direction": "read",
        "weight_consumer_bytes_per_cycle": 128,
    }
    event = schedule_global_gdn(
        [op], core_count=1,
        noc_completion_latency_by_core_op={(0, 0): 2},
        external_completion_latency_by_core_op={(0, 0): 3},
        joint_completion_latency_by_core_op={(0, 0): 5},
    )
    assert event["makespan_cycles_per_gdn_layer"] == 18
    assert event["joint_completion_latency_by_core_op"] == [
        {"core": 0, "op_id": 0, "delay_cycles": 5}
    ]
    assert event["dram_total_bytes"] == event["noc_leaf_bytes"] == 1024


def test_p90_chunking_conserves_packets_and_deduplicates_shared_chunks() -> None:
    graph = _graph()
    flows = _export_flows(graph, _schedule(graph, {}))
    chunks = _chunks(flows)
    reads = _physical_read_chunks(graph, chunks)
    writes = [chunk for chunk in chunks if chunk["flow_type"] == "dram_write"]
    assert len(flows) == 8
    assert len(chunks) == 80
    assert len(reads) == 48
    assert len(writes) == 16
    assert sum(chunk["bytes"] for chunk in chunks) == 163840
    assert sum(chunk["packet_count_256B"] for chunk in chunks) == 640
    assert sum(chunk["bytes"] for chunk in reads + writes) == 131072
    assert sum(chunk["bytes"] // 32 for chunk in reads) == 3072
    assert sum(chunk["bytes"] // 32 for chunk in writes) == 1024
    shared = [chunk for chunk in reads if chunk["op_id"] == 1]
    assert len(shared) == 16
    assert {chunk["core"] for chunk in shared} == {0}


def test_p90_every_iteration_covers_all_chunks_requests_and_hashes() -> None:
    evidence = _evidence()
    iterations = evidence["iterations"]
    assert len(iterations) >= 2
    assert iterations[-1]["fixed_point"] is True
    assert all(not row["fixed_point"] for row in iterations[:-1])
    assert iterations[-1]["input_joint_delays"] == iterations[-1]["updated_joint_delays"]
    for row in iterations:
        assert row["flow_count"] == len(row["flows"]) == len(row["flow_results"]) == 8
        assert row["chunk_flow_count"] == len(row["chunk_results"]) == 80
        assert row["packet_count"] == 640
        assert row["dram_request_count"] == 4096
        assert row["read_dram"]["flow_count"] == 48
        assert row["write_dram"]["flow_count"] == 16
        assert row["noc_leaf_bytes"] == 163840
        assert row["dram_total_bytes"] == 131072
        assert row["operation_count"] == 8
        assert row["booksim"]["accepted_packets_derived"] == 640
        for stage, requests in (("read_dram", 3072), ("write_dram", 1024)):
            for key in ("request", "completion"):
                path = ROOT / row[stage][f"{key}_file"]
                assert hashlib.sha256(path.read_bytes()).hexdigest() == row[stage][f"{key}_sha256"]
                assert len(path.read_text(encoding="utf-8").splitlines()) == requests
        noc_path = ROOT / row["booksim"]["completion_file"]
        assert hashlib.sha256(noc_path.read_bytes()).hexdigest() == row["booksim"]["completion_sha256"]
        assert len(noc_path.read_text(encoding="utf-8").splitlines()) == 81


def test_p90_chunk_dependencies_and_original_flow_completion_are_exact() -> None:
    evidence = _evidence()
    for row in evidence["iterations"]:
        writes = {item["flow_id"]: item for item in row["write_dram"]["flows"]}
        by_original = {}
        for chunk in row["chunk_results"]:
            by_original.setdefault(chunk["original_flow_id"], []).append(chunk)
            assert chunk["noc_first_injection_cycle"] >= chunk["noc_scheduled_start_cycle"]
            if chunk["flow_type"] == "dram_read":
                assert chunk["noc_scheduled_start_cycle"] == chunk["dram_completion_cycle"]
            else:
                write = writes[chunk["chunk_id"]]
                assert write["stage_start_cycle"] == chunk["noc_completion_cycle"]
                assert write["first_issue_cycle"] >= chunk["noc_completion_cycle"]
        for flow in row["flow_results"]:
            related = by_original[flow["flow_id"]]
            if flow["flow_type"] == "dram_read":
                final = max(chunk["noc_completion_cycle"] for chunk in related)
            else:
                final = max(writes[chunk["chunk_id"]]["dram_completion_global_cycle"] for chunk in related)
            assert flow["chunked_final_completion_cycle"] == final
            assert flow["updated_joint_delay_cycles"] == final - flow["event_ideal_finish_cycle"]


def test_p90_fixed_point_replays_and_preserves_comparison_scope() -> None:
    evidence = _evidence()
    p87 = json.loads(P87.read_text(encoding="utf-8"))
    delays = {
        (row["core"], row["op_id"]): row["delay_cycles"]
        for row in evidence["fixed_point_joint_delays"]
    }
    graph = _graph()
    event = _schedule(graph, delays)
    assert evidence["fixed_point_event_replay_verified"] is True
    assert event["makespan_cycles_per_gdn_layer"] == evidence["fixed_point_cycles"]
    assert _export_flows(graph, event) == evidence["iterations"][-1]["flows"]
    assert event["joint_completion_latency_by_core_op"] == evidence["fixed_point_joint_delays"]
    assert evidence["cycle_change_vs_p87"] == evidence["fixed_point_cycles"] - p87["fixed_point_cycles"]
    assert hashlib.sha256(P87.read_bytes()).hexdigest() == evidence["input_sha256"]["P87"]
    assert "remain coarser than beat-level" in evidence["limitations"][0]
    text = REPORT.read_text(encoding="utf-8")
    assert "2 KiB分块允许更多重叠" in text
    assert "仍不是逐请求或逐拍流式耦合" in text
    assert "不产生生产Qwen" in text
