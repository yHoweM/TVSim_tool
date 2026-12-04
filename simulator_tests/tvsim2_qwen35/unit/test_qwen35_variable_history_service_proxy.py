from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_service_proxy/qwen35_variable_history_service_proxy_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p105_Qwen35_可变History服务代理误差_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P105 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p105_exact_service_reproduces_p103_and_all_event_identities() -> None:
    evidence = _evidence()
    reproduction = evidence["exact_p103_reproduction"]
    assert reproduction["makespan_cycle_delta_vs_p103"] == 0
    assert reproduction["energy_delta_j_vs_p103"] == 0
    assert reproduction["request_completion_cycles_equal_to_p103"] is True
    exact, proxy = evidence["results"]
    assert len(exact["events"]) == len(proxy["events"]) == 511
    assert exact["decode_group_count"] == proxy["decode_group_count"] == 509
    assert exact["cached_decode_steps"] == proxy["cached_decode_steps"] == 510
    for exact_event, proxy_event in zip(exact["events"], proxy["events"], strict=True):
        assert exact_event["phase"] == proxy_event["phase"]
        assert exact_event["resource"] == proxy_event["resource"]
        if exact_event["phase"] == "decode":
            for field in ("request_ids", "request_histories", "request_token_indices", "group_size"):
                assert exact_event[field] == proxy_event[field]
    grouped = [event for event in exact["events"] if event["phase"] == "decode" and event["group_size"] == 2]
    assert len(grouped) == 1
    assert grouped[0]["request_histories"] == [1024, 1026]


def test_p105_event_deltas_match_the_single_anchor_cost_substitution() -> None:
    evidence = _evidence()
    rows = evidence["event_timeline_comparison"]
    assert len(rows) == 511
    grouped = [row for row in rows if row["phase"] == "decode" and row["group_size"] == 2]
    assert len(grouped) == 1
    group = grouped[0]
    expected_cycle_delta = evidence["proxy_anchor"]["cycles"] - evidence["exact_anchor"]["cycles"]
    expected_dram_delta = evidence["proxy_anchor"]["dram_total_bytes"] - evidence["exact_anchor"]["dram_total_bytes"]
    expected_energy_delta = evidence["proxy_anchor"]["dynamic_energy_j"] - evidence["exact_anchor"]["dynamic_energy_j"]
    assert group["standalone_cycles_delta"] == pytest.approx(expected_cycle_delta)
    assert group["dram_bytes_delta"] == pytest.approx(expected_dram_delta)
    assert group["dynamic_energy_delta_j"] == pytest.approx(expected_energy_delta)
    assert all(row["standalone_cycles_delta"] == 0 for row in rows if row["event_index"] != group["event_index"])
    assert all(row["start_delta_cycles"] == 0 for row in rows[:group["event_index"]])
    summary = evidence["summary"]
    assert summary["max_absolute_event_start_delta_cycles"] == max(abs(row["start_delta_cycles"]) for row in rows)
    assert summary["max_absolute_event_end_delta_cycles"] == max(abs(row["end_delta_cycles"]) for row in rows)
    assert summary["p95_ttft_delta_cycles"] == 0


def test_p105_request_and_global_errors_are_recomputable() -> None:
    evidence = _evidence()
    exact, proxy = evidence["results"]
    for row in evidence["request_comparison"]:
        request_id = row["request_id"]
        exact_request = next(item for item in exact["requests"] if item["request_id"] == request_id)
        proxy_request = next(item for item in proxy["requests"] if item["request_id"] == request_id)
        assert row["completion_delta_cycles"] == pytest.approx(
            proxy_request["completion_cycle"] - exact_request["completion_cycle"]
        )
        assert row["average_tpot_error_percent"] == pytest.approx(
            100 * (proxy_request["average_tpot_cycles"] / exact_request["average_tpot_cycles"] - 1)
        )
        assert row["ttft_delta_cycles"] == 0
    for field, comparison in evidence["comparison"].items():
        assert comparison["exact"] == exact[field]
        assert comparison["proxy"] == proxy[field]
        assert comparison["delta"] == pytest.approx(proxy[field] - exact[field])
        assert comparison["error_percent"] == pytest.approx(100 * (proxy[field] / exact[field] - 1))
    assert evidence["summary"]["max_absolute_request_completion_delta_cycles"] == max(
        abs(row["completion_delta_cycles"]) for row in evidence["request_comparison"]
    )


def test_p105_scope_separates_cost_error_from_policy_error() -> None:
    evidence = _evidence()
    assert "only request histories 1024/1026" in evidence["scope"]["policy"]
    assert "continuous multi-event variable grouping" in evidence["scope"]["not_covered"]
    assert "isolates cost error rather than scheduling-policy error" in evidence["limitations"][1]
    assert "508 unchanged G1 events" in evidence["limitations"][2]
    text = REPORT.read_text(encoding="utf-8")
    assert "不能据此宣称连续variable grouping的普遍代理精度" in text
    assert "P106" in text
