from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_dram_compare/qwen35_candidate_dram_compare_v1.json"
EXPECTED = {
    "p1_sa1_d4t8_fixed_prefill": (25, 56),
    "p1_sa1_d8t16_fixed_prefill": (157, 56),
    "p4_sa1_d12t16_fixed_prefill": (25, 64),
    "p4_sa1_d16t16_fixed_prefill": (25, 72),
}


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P78 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p78_all_candidates_have_192_real_conserved_requests() -> None:
    evidence = _evidence()
    assert {row["configuration"] for row in evidence["results"]} == set(EXPECTED)
    for row in evidence["results"]:
        request_path = ROOT / row["request_file"]
        completion_path = ROOT / row["completion_file"]
        requests = [json.loads(line) for line in request_path.read_text(encoding="utf-8").splitlines()]
        completions = [json.loads(line) for line in completion_path.read_text(encoding="utf-8").splitlines()]
        assert len(requests) == len(completions) == row["request_count"] == 192
        assert hashlib.sha256(request_path.read_bytes()).hexdigest() == row["request_sha256"]
        assert hashlib.sha256(completion_path.read_bytes()).hexdigest() == row["completion_sha256"]
        assert {item["request_id"] for item in requests} == {item["request_id"] for item in completions}
        assert row["queue_retries"] == 0
        assert row["flows"][0]["read_latency_memory_cycles_min"] == 36
        assert row["flows"][0]["read_latency_memory_cycles_mean"] == 48.0
        assert row["flows"][0]["read_latency_memory_cycles_max"] == 62


def test_p78_real_write_phase_and_joint_cycle_changes_are_preserved() -> None:
    evidence = _evidence()
    for row in evidence["results"]:
        write_extra, joint_delta = EXPECTED[row["configuration"]]
        assert row["flows"][0]["extra_completion_delay_cycles"] == 37
        assert row["flows"][1]["extra_completion_delay_cycles"] == write_extra
        assert row["joint_cycle_change"] == joint_delta
        assert row["joint_feedback_cycles"] - row["baseline_cycles"] == joint_delta
        event = row["joint_feedback_event"]
        assert event["external_completion_latency_by_op"] == row["dram_delays_by_op"]
        assert event["noc_completion_latency_by_op"] == row["noc_delays_by_op"]
        assert event["dram_total_bytes"] == 8886845440
        assert event["noc_leaf_bytes"] == 9389539328


def test_p78_d12_reuses_p75_real_completions_without_changing_values() -> None:
    evidence = _evidence()
    row = next(item for item in evidence["results"] if item["configuration"] == "p4_sa1_d12t16_fixed_prefill")
    assert row["ramulator_source"] == "P75 cached real Ramulator2 completions"
    assert row["dram_delays_by_op"] == {"0": 37, "9555": 25}
    assert row["joint_feedback_cycles"] == 71940097


def test_p78_scope_is_independent_one_pass_not_simultaneous_cosimulation() -> None:
    evidence = _evidence()
    assert "not simultaneous co-simulation" in evidence["scope"]["status"]
    assert "independent runs" in evidence["limitations"][2]
    assert "not a final physical tensor map" in evidence["limitations"][1]
