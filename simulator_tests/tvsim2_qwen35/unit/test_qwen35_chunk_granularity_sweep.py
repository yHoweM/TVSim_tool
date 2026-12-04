from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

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
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_chunk_granularity_sweep/qwen35_chunk_granularity_sweep_v1.json"
P87 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/qwen35_fulltrace_causal_fixed_point_v1.json"
P90 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_chunked_causal_fixed_point/qwen35_chunked_causal_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p91_Qwen35_分块粒度敏感性对照_20261204.md"
EXPECTED = {
    512: (320, 192, 64),
    2048: (80, 48, 16),
    8192: (20, 12, 4),
}


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P91 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p91_chunk_sizes_change_only_granularity() -> None:
    graph = _graph()
    flows = _export_flows(graph, _schedule(graph, {}))
    for size, (chunk_count, read_count, write_count) in EXPECTED.items():
        chunks = _chunks(flows, size)
        reads = _physical_read_chunks(graph, chunks)
        writes = [chunk for chunk in chunks if chunk["flow_type"] == "dram_write"]
        assert len(chunks) == chunk_count
        assert len(reads) == read_count
        assert len(writes) == write_count
        assert sum(chunk["packet_count_256B"] for chunk in chunks) == 640
        assert sum(chunk["bytes"] for chunk in chunks) == 163840
        assert sum(chunk["bytes"] for chunk in reads + writes) == 131072
        assert sum(chunk["bytes"] // 32 for chunk in reads + writes) == 4096


def test_p91_every_sample_reaches_fixed_point_with_full_conservation() -> None:
    evidence = _evidence()
    assert evidence["chunk_sizes_bytes"] == [512, 2048, 8192]
    for result in evidence["results"]:
        chunk_count, read_count, write_count = EXPECTED[result["chunk_bytes"]]
        assert result["iterations"][-1]["fixed_point"] is True
        assert all(not row["fixed_point"] for row in result["iterations"][:-1])
        assert result["iterations"][-1]["input_joint_delays"] == result["iterations"][-1]["updated_joint_delays"]
        for row in result["iterations"]:
            assert row["chunk_flow_count"] == len(row["chunk_results"]) == chunk_count
            assert row["packet_count"] == 640
            assert row["dram_request_count"] == 4096
            assert row["read_dram"]["flow_count"] == read_count
            assert row["write_dram"]["flow_count"] == write_count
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
            assert len(noc_path.read_text(encoding="utf-8").splitlines()) == chunk_count + 1


def test_p91_all_chunks_keep_direction_and_completion_identity() -> None:
    evidence = _evidence()
    for result in evidence["results"]:
        for row in result["iterations"]:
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


def test_p91_reusable_core_replays_each_fixed_point_and_reproduces_p90() -> None:
    evidence = _evidence()
    p87 = json.loads(P87.read_text(encoding="utf-8"))
    p90 = json.loads(P90.read_text(encoding="utf-8"))
    graph = _graph()
    for result in evidence["results"]:
        delays = {
            (row["core"], row["op_id"]): row["delay_cycles"]
            for row in result["fixed_point_joint_delays"]
        }
        event = _schedule(graph, delays)
        assert result["fixed_point_event_replay_verified"] is True
        assert event["makespan_cycles_per_gdn_layer"] == result["fixed_point_cycles"]
        assert _export_flows(graph, event) == result["iterations"][-1]["flows"]
        assert result["cycle_change_vs_p87"] == result["fixed_point_cycles"] - p87["fixed_point_cycles"]
    reproduced = next(row for row in evidence["results"] if row["chunk_bytes"] == 2048)
    assert reproduced["fixed_point_cycles"] == p90["fixed_point_cycles"] == 2596
    assert evidence["reusable_2kib_reproduction_delta_cycles"] == 0
    sampled_min = min(evidence["results"], key=lambda row: (row["fixed_point_cycles"], row["chunk_bytes"]))
    assert evidence["sampled_min_chunk_bytes"] == sampled_min["chunk_bytes"]
    assert evidence["sampled_min_cycles"] == sampled_min["fixed_point_cycles"]


def test_p91_scope_does_not_claim_global_optimum_or_production_benefit() -> None:
    evidence = _evidence()
    assert "not a global granularity optimization" in evidence["limitations"][0]
    assert "no global optimum" in evidence["scope"]["selection"]
    text = REPORT.read_text(encoding="utf-8")
    assert "不声明全局最优或单调规律" in text
    assert "不是逐请求或逐拍流式耦合" in text
    assert "不产生生产Qwen收益" in text
