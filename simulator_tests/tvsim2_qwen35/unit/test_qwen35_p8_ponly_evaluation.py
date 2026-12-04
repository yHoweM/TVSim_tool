from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p8_ponly_evaluation/qwen35_p8_ponly_evaluation_v1.json"
P49 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/anchors/p_only_h1024.json"
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
P82 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_uncore_reevaluation/qwen35_uncore_reevaluation_v1.json"
NAME = "p8_sa2_d4t8_p_only_fair"


def _external_op(kind: str = "x_load", engine: str = "dma") -> dict:
    return {
        "id": 0, "name": "external_test", "kind": kind, "engine": engine,
        "deps": [], "succs": [], "duration": 1, "external": True,
        "external_transfer_kib": 1, "external_direction": "read",
        "weight_consumer_bytes_per_cycle": 128,
    }


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P84 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p84_optional_trace_and_joint_delay_contract() -> None:
    baseline = schedule_global_gdn([_external_op()], core_count=1, collect_trace=True)
    assert baseline["makespan_cycles_per_gdn_layer"] == 8
    assert len(baseline["trace_events"]) == 2
    feedback = schedule_global_gdn(
        [_external_op()], core_count=1, collect_trace=True,
        noc_completion_latency_by_core_op={(0, 0): 5},
        external_completion_latency_by_op={0: 3},
    )
    assert feedback["makespan_cycles_per_gdn_layer"] == 16
    assert feedback["dram_total_bytes"] == baseline["dram_total_bytes"] == 1024
    assert feedback["noc_leaf_bytes"] == baseline["noc_leaf_bytes"] == 1024
    starts = [row for row in feedback["trace_events"] if row["event"] == "start"]
    assert starts[0]["leaf_occupancy_cycles"] == 8
    assert starts[0]["service_cycles"] == 16


def test_p84_broadcast_trace_has_per_core_delays_without_duplicate_dram_read() -> None:
    op = _external_op(kind="input_projection", engine="sa")
    baseline = schedule_global_gdn([op], core_count=2, collect_trace=True)
    assert baseline["makespan_cycles_per_gdn_layer"] == 8
    assert baseline["dram_weight_bytes"] == 1024
    assert baseline["noc_leaf_bytes"] == 2048
    feedback = schedule_global_gdn(
        [op], core_count=2, collect_trace=True,
        noc_completion_latency_by_core_op={(0, 0): 5},
    )
    assert feedback["makespan_cycles_per_gdn_layer"] == 13
    starts = [row for row in feedback["trace_events"] if row["event"] == "start"]
    assert {(row["core"], row["op_id"]) for row in starts} == {(0, 0), (1, 0)}
    assert feedback["dram_weight_bytes"] == 1024
    assert feedback["noc_leaf_bytes"] == 2048


def test_p84_p49_anchor_and_p_only_flow_endpoints_are_conserved() -> None:
    evidence = _evidence()
    anchor = json.loads(P49.read_text(encoding="utf-8"))
    assert evidence["configuration"] == NAME
    assert evidence["baseline_cycles"] == anchor["cycles"]
    assert evidence["full_event_noc_bytes"] == anchor["noc_leaf_bytes"]
    assert evidence["network"]["total_nodes"] == 14
    flow_path = ROOT / evidence["flow_file"]
    assert hashlib.sha256(flow_path.read_bytes()).hexdigest() == evidence["flow_sha256"]
    flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
    assert len(flows) == evidence["full_event_flow_count"]
    for flow in flows:
        assert 0 <= flow["core"] < 8
        if flow["flow_type"] == "dram_read":
            assert flow["source"] == 13 and flow["destination"] == flow["core"]
        else:
            assert flow["source"] == flow["core"] and flow["destination"] == 13
    assert sum(flow["bytes"] for flow in flows) == anchor["noc_leaf_bytes"]


def test_p84_booksim_ramulator_and_joint_feedback_are_conserved() -> None:
    evidence = _evidence()
    booksim = evidence["booksim"]
    assert booksim["scheduled_packets"] > 0
    assert booksim["scheduled_packets"] <= 4096
    assert booksim["injected_packets_derived"] == booksim["accepted_packets_derived"]
    assert booksim["scheduled_packets"] == booksim["accepted_packets_derived"]
    dram = evidence["dram"]
    assert dram["request_count"] > 0
    assert dram["queue_retries"] == 0
    completion_path = ROOT / dram["completion_file"]
    completions = [json.loads(line) for line in completion_path.read_text(encoding="utf-8").splitlines()]
    assert len(completions) == dram["request_count"]
    assert evidence["joint_feedback_cycles"] > evidence["baseline_cycles"]
    assert evidence["joint_cycle_change"] == (
        evidence["joint_feedback_cycles"] - evidence["baseline_cycles"]
    )
    event = evidence["joint_feedback_event"]
    assert event["noc_completion_latency_by_core_op"] == evidence["noc_delays"]
    assert event["dram_total_bytes"] == anchor_bytes("dram_total_bytes")
    assert event["noc_leaf_bytes"] == anchor_bytes("noc_leaf_bytes")


def anchor_bytes(key: str) -> int:
    return json.loads(P49.read_text(encoding="utf-8"))[key]


def test_p84_thermal_uses_p82_outline_and_p_only_power_attribution() -> None:
    evidence = _evidence()
    p82 = json.loads(P82.read_text(encoding="utf-8"))
    outline = next(
        row["stack_outline_mm2"] for row in p82["area_scenarios"]
        if row["configuration"] == NAME and row["tier"] == "nominal"
    )
    assert evidence["stack_outline_mm2"] == outline
    assert len(evidence["thermal"]) == 3
    for point in evidence["thermal"]:
        assert point["stack_outline_mm2"] == outline
        assert point["compute_policy"] == "p_only"
        assert point["power_breakdown_w"]["P_Compute"] > 0
        assert point["power_breakdown_w"]["D_Compute"] == 0
        assert math.isclose(
            sum(point["power_breakdown_w"].values()), point["average_power_w"], rel_tol=1e-9
        )
        assert "Simulation complete" in (
            ROOT / point["artifact_dir"] / "hotspot.log"
        ).read_text(encoding="utf-8")
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    p8 = next(row for row in p67["top8"] if row["configuration"] == NAME)
    mixed = next(row for row in evidence["thermal"] if row["scenario"] == "mixed")
    assert mixed["baseline_output_tokens_per_second"] == (
        p8["metrics_by_scenario"]["mixed"]["aggregate_output_tokens_per_second"]
    )


def test_p84_scope_preserves_backend_and_service_limitations() -> None:
    evidence = _evidence()
    assert "not iterative co-simulation" in evidence["limitations"][1]
    assert "rather than full multi-request trace replay" in evidence["limitations"][2]
    assert "P-only" in evidence["scope"]["event"]
