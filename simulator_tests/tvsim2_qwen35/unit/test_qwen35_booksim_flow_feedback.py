from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import select_trace_prefix

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_booksim_flow_feedback/qwen35_booksim_flow_feedback_v1.json"
P72 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P74 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p74_scheduler_applies_delay_only_to_selected_operation() -> None:
    ops = [{
        "id": 0, "name": "transfer", "core": 0, "engine": "dma",
        "kind": "x_load", "duration": 1, "deps": set(), "succs": [],
        "external_transfer_kib": 1, "external_direction": "read",
    }]
    baseline = schedule_dtree_partition(ops, core_count=1, dram_bytes_per_cycle=128)
    delayed = schedule_dtree_partition(
        ops, core_count=1, dram_bytes_per_cycle=128,
        noc_completion_latency_by_op={0: 5},
    )
    assert baseline["makespan_cycles_per_gdn_layer"] == 8
    assert delayed["makespan_cycles_per_gdn_layer"] == 13
    assert delayed["noc_completion_latency_by_op"] == {0: 5}
    with pytest.raises(ValueError, match="per-operation"):
        schedule_dtree_partition(ops, core_count=1, noc_completion_latency_by_op={0: -1})


def test_p74_directed_pacing_and_completion_csv_are_exact() -> None:
    evidence = _evidence()
    row = evidence["directed_pacing_check"]
    assert row["injection_events_source_pid_cycle"] == [
        [17, 0, 0], [4, 1, 1], [17, 2, 4], [17, 3, 5],
    ]
    with (ROOT / row["completion_file"]).open(newline="", encoding="utf-8") as handle:
        completions = {int(item["flow_id"]): item for item in csv.DictReader(handle)}
    assert set(completions) == {100, 101, 102}
    assert int(completions[100]["expected_packets"]) == 2
    assert int(completions[100]["accepted_packets"]) == 2
    assert int(completions[100]["first_injection_cycle"]) == 0


def test_p74_real_trace_uses_p72_leaf_occupancy_and_conserves_every_flow() -> None:
    evidence = _evidence()
    row = evidence["booksim"]
    p72 = json.loads(P72.read_text(encoding="utf-8"))
    flows = [json.loads(line) for line in (ROOT / p72["flow_file"]).read_text(encoding="utf-8").splitlines()]
    selected = select_trace_prefix(flows)
    expected = "".join(
        f"{flow['start_cycle']} {flow['source']} {flow['destination']} "
        f"{flow['packet_count_256B']} {flow['leaf_occupancy_cycles']} {index}\n"
        for index, flow in enumerate(selected)
    )
    trace_path = ROOT / row["trace_file"]
    assert trace_path.read_text(encoding="utf-8") == expected
    assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == row["trace_sha256"]
    completion_path = ROOT / row["completion_file"]
    assert hashlib.sha256(completion_path.read_bytes()).hexdigest() == row["completion_sha256"]
    with completion_path.open(newline="", encoding="utf-8") as handle:
        completions = {int(item["flow_id"]): item for item in csv.DictReader(handle)}
    assert set(completions) == set(range(len(selected)))
    for index, flow in enumerate(selected):
        completion = completions[index]
        result = row["flow_results"][index]
        assert int(completion["expected_packets"]) == flow["packet_count_256B"]
        assert int(completion["accepted_packets"]) == flow["packet_count_256B"]
        assert int(completion["first_injection_cycle"]) == flow["start_cycle"]
        assert result["extra_completion_delay_cycles"] == max(
            0, int(completion["completion_cycle"]) - flow["finish_cycle"]
        )


def test_p74_feedback_is_per_operation_and_conserves_traffic() -> None:
    evidence = _evidence()
    feedback = evidence["tvsim_feedback"]
    flows = evidence["booksim"]["flow_results"]
    expected = {str(row["op_id"]): row["extra_completion_delay_cycles"] for row in flows if row["extra_completion_delay_cycles"]}
    assert feedback["delays_by_op"] == expected
    event = feedback["event"]
    assert event["noc_completion_latency_by_op"] == expected
    assert feedback["feedback_cycles"] - feedback["baseline_cycles"] == feedback["cycle_change"] == 27
    assert event["makespan_cycles_per_gdn_layer"] == feedback["feedback_cycles"]
    assert feedback["bytes_and_operation_count_conserved"] is True
    assert event["noc_leaf_bytes"] == 9389539328
    assert event["operation_count"] == 180015


def test_p74_scope_does_not_claim_iterative_full_trace_closure() -> None:
    evidence = _evidence()
    assert evidence["booksim"]["scheduled_packets"] == 3872
    assert "not full-trace or cross-candidate ranking" in evidence["scope"]["status"]
    assert "without regenerating/reinjecting" in evidence["limitations"][1]
