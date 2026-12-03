from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p2_evaluation/qwen35_p2_evaluation_v1.json"
NAME = "p2_sa1_d8t16_fixed_prefill"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P81 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p81_flow_relabeling_and_anynet_have_exact_p2_endpoints() -> None:
    evidence = _evidence()
    assert evidence["configuration"] == NAME
    assert evidence["network"]["total_nodes"] == 12
    flow_path = ROOT / evidence["flow_file"]
    assert hashlib.sha256(flow_path.read_bytes()).hexdigest() == evidence["flow_sha256"]
    flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
    for flow in flows:
        assert 0 <= flow["source"] < 12 and 0 <= flow["destination"] < 12
        if flow["flow_type"] == "dram_read":
            assert flow["source"] == 11 and 2 <= flow["destination"] <= 9
        elif flow["flow_type"] == "dram_write":
            assert 2 <= flow["source"] <= 9 and flow["destination"] == 11
        elif flow["flow_type"] == "shared_activation_read":
            assert flow["source"] == 10
        else:
            assert flow["destination"] == 10


def test_p81_new_booksim_prefix_and_joint_feedback_are_conserved() -> None:
    evidence = _evidence()
    booksim = evidence["booksim"]
    assert booksim["scheduled_packets"] == 3104
    assert booksim["injected_packets_derived"] == booksim["accepted_packets_derived"] == 3104
    assert evidence["dram_requests"] == 192
    assert evidence["dram_queue_retries"] == 0
    assert evidence["dram_reused_from"] == "p1_sa1_d8t16_fixed_prefill"
    assert evidence["baseline_cycles"] == 72408081
    assert evidence["joint_feedback_cycles"] == 72408137
    assert evidence["joint_cycle_change"] == 56
    event = evidence["joint_feedback_event"]
    assert event["noc_completion_latency_by_op"] == evidence["noc_delays_by_op"]
    assert event["noc_leaf_bytes"] == 9389539328


def test_p81_three_hotspot_points_conserve_power_and_sustained_throughput() -> None:
    evidence = _evidence()
    assert len(evidence["thermal"]) == 3
    for point in evidence["thermal"]:
        assert math.isclose(sum(point["power_breakdown_w"].values()), point["average_power_w"], rel_tol=1e-9)
        assert point["max_temperature_c"] < 85
        assert point["thermal_derating_required"] is False
        assert point["sustained_output_tokens_per_second"] == point["baseline_output_tokens_per_second"]
        assert "Simulation complete" in (ROOT / point["artifact_dir"] / "hotspot.log").read_text(encoding="utf-8")
    mixed = next(point for point in evidence["thermal"] if point["scenario"] == "mixed")
    assert mixed["average_power_w"] == pytest.approx(2.1763289190)
    assert mixed["max_temperature_c"] == pytest.approx(52.16)


def test_p81_scope_does_not_claim_full_trace_or_new_dram_run() -> None:
    evidence = _evidence()
    assert "exact reuse" in evidence["scope"]["dram"]
    assert "not fully packet-simulated" in evidence["limitations"][0]
    assert "not iterative co-simulation" in evidence["limitations"][1]
