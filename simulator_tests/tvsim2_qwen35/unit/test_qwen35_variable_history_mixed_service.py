from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_grouped_mixed_service import (
    GroupedMixedServiceScheduler,
    GroupedPhaseCost,
)
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import PhaseCost, RequestSpec

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_mixed_service/qwen35_variable_history_mixed_service_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p103_Qwen35_可变History完整Mixed服务_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P103 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _g1_cost(group: int, history: int) -> GroupedPhaseCost:
    assert group == 1
    return GroupedPhaseCost(300 + history - 1024, 24000, 1.0, 1000)


def test_p103_exact_anchor_forms_variable_g2_and_records_each_member() -> None:
    requests = [RequestSpec("r0", 0, 4), RequestSpec("r1", 0, 4)]

    def variable_cost(histories: tuple[int, int]) -> GroupedPhaseCost | None:
        if histories != (1024, 1025):
            return None
        return GroupedPhaseCost(500, 36000, 1.5, 2000)

    result = GroupedMixedServiceScheduler(
        requests,
        PhaseCost(100, 1000, 10),
        _g1_cost,
        max_group_size=2,
        formation_timeout_cycles=0,
        variable_decode_cost=variable_cost,
        frequency_hz=1000,
    ).run()
    grouped = [event for event in result["events"] if event["phase"] == "decode" and event["group_size"] == 2]
    assert len(grouped) == 1
    assert grouped[0]["request_ids"] == ["r1", "r0"]
    assert grouped[0]["request_histories"] == [1024, 1025]
    assert grouped[0]["request_token_indices"] == [0, 1]
    assert result["cached_decode_steps"] == 6
    assert result["decode_group_count"] == 5
    assert all(request["final_history_tokens"] == 1027 for request in result["requests"])


def test_p103_unsupported_pairs_fall_back_to_unchanged_g1() -> None:
    requests = [RequestSpec("r0", 0, 4), RequestSpec("r1", 0, 4)]
    baseline = GroupedMixedServiceScheduler(
        requests,
        PhaseCost(100, 1000, 10),
        _g1_cost,
        max_group_size=1,
        formation_timeout_cycles=0,
        frequency_hz=1000,
    ).run()
    fallback = GroupedMixedServiceScheduler(
        requests,
        PhaseCost(100, 1000, 10),
        _g1_cost,
        max_group_size=2,
        formation_timeout_cycles=0,
        variable_decode_cost=lambda histories: None,
        frequency_hz=1000,
    ).run()
    assert fallback["makespan_cycles"] == pytest.approx(baseline["makespan_cycles"])
    assert fallback["energy_j"] == pytest.approx(baseline["energy_j"])
    assert [row["completion_cycle"] for row in fallback["requests"]] == pytest.approx(
        [row["completion_cycle"] for row in baseline["requests"]]
    )
    assert all(event["group_size"] == 1 for event in fallback["events"] if event["phase"] == "decode")


def test_p103_real_anchor_and_complete_service_conservation() -> None:
    evidence = _evidence()
    anchor = evidence["anchor"]
    artifact = json.loads((ROOT / anchor["artifact"]).read_text(encoding="utf-8"))
    expected_macs = sum(independent_dtree_macs(8, history)["total"] for history in (1024, 1026))
    assert anchor["request_histories"] == [1024, 1026]
    assert anchor["total_padded_macs"] == expected_macs
    assert artifact["mac_audit"]["graph"]["total_padded"] == expected_macs
    assert sum(core["mac_count"] for core in artifact["event"]["per_core"]) == expected_macs
    assert anchor["dram_weight_bytes"] == artifact["event"]["dram_weight_bytes"]
    baseline, variable = evidence["results"]
    assert baseline["decode_group_count"] == 510
    assert variable["decode_group_count"] == 509
    assert evidence["summary"]["variable_g2_events"] == 1
    assert evidence["summary"]["variable_g1_events"] == 508
    assert variable["output_tokens"] == 4096
    assert variable["cached_decode_steps"] == 510
    grouped = next(event for event in variable["events"] if event["phase"] == "decode" and event["group_size"] == 2)
    assert grouped["request_histories"] == [1024, 1026]
    assert grouped["request_token_indices"] == [0, 2]
    by_request = defaultdict(list)
    for event in variable["events"]:
        if event["phase"] != "decode":
            continue
        for request_id, history, token_index in zip(
            event["request_ids"], event["request_histories"], event["request_token_indices"], strict=True
        ):
            assert history == 1024 + token_index
            by_request[request_id].append(token_index)
    for request in variable["requests"]:
        assert request["final_history_tokens"] == 1279
        assert sorted(by_request[request["request_id"]]) == list(range(255))
    reproduction = evidence["g1_unchanged_scheduler_reproduction"]
    assert reproduction["makespan_cycle_delta"] == 0
    assert reproduction["request_completion_cycles_equal"] is True


def test_p103_scope_does_not_claim_general_qos_or_arbitrary_history_costs() -> None:
    evidence = _evidence()
    assert "only the exact anchored pair" in evidence["scope"]["scheduling"]
    assert "arbitrary history-pair interpolation" in evidence["scope"]["not_covered"]
    assert "do not establish an arbitrary-history cost map or a general QoS benefit" in evidence["limitations"][0]
    text = REPORT.read_text(encoding="utf-8")
    assert "不构成任意history成本映射或普遍QoS收益" in text
    assert "P104" in text
