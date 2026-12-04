from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_address_reuse_sensitivity import (
    _load,
    _map_requests,
    _regions,
)

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_address_reuse_sensitivity/qwen35_address_reuse_sensitivity_v1.json"
P89 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_causal_replay/qwen35_service_chain_causal_replay_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p92_Qwen35_三请求地址复用敏感性_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P92 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p92_regions_reuse_weights_and_keep_private_buffers_disjoint() -> None:
    regions = _regions()
    assert sum(region["bytes"] for region in regions.values()) == 131072
    spans = []
    for key, region in regions.items():
        spans.append((region["base"], region["base"] + region["bytes"], key))
    for index, (start, end, key) in enumerate(spans):
        assert end - start == (32768 if key == ("weight",) else 16384)
        for other_start, other_end, other_key in spans[index + 1:]:
            assert end <= other_start or other_end <= start, (key, other_key)
    evidence = _evidence()
    requests = _load(ROOT / evidence["read"]["request_file"]) + _load(ROOT / evidence["write"]["request_file"])
    weight_sets = [
        {row["address"] for row in requests if row["op_id"] == op_id}
        for op_id in (1, 5, 9)
    ]
    assert weight_sets[0] == weight_sets[1] == weight_sets[2]
    assert len(weight_sets[0]) == 1024
    for local, name in ((0, "x0"), (2, "xstore"), (3, "x3")):
        core_sets = [
            {row["address"] for row in requests if row["op_id"] % 4 == local and row["core"] == core}
            for core in range(2)
        ]
        assert core_sets[0].isdisjoint(core_sets[1])
        assert all(row["region"] == [name, row["core"]] for row in requests if row["op_id"] % 4 == local)


def test_p92_mapping_preserves_request_identity_phase_and_channel_rule() -> None:
    evidence = _evidence()
    p89_final = json.loads(P89.read_text(encoding="utf-8"))["iterations"][-1]
    for stage in ("read", "write"):
        original = _load(ROOT / p89_final[f"{stage}_dram"]["request_file"])
        mapped = _load(ROOT / evidence[stage]["request_file"])
        assert len(original) == len(mapped)
        for before, after in zip(original, mapped, strict=True):
            assert after["request_id"] == before["request_id"]
            assert after["issue_cycle"] == before["issue_cycle"]
            assert after["size_bytes"] == before["size_bytes"] == 32
            assert after["original_address"] == before["address"]
            assert after["channel"] == (after["address"] // 32) % 5


def test_p92_all_requests_completions_and_hashes_are_conserved() -> None:
    evidence = _evidence()
    assert evidence["request_count"] == 12288
    assert evidence["unique_address_count"] == 4096
    assert evidence["p89_unique_address_count"] == 12288
    assert evidence["address_footprint_bytes"] == 131072
    assert evidence["p89_packed_footprint_bytes"] == 393216
    for stage, count in (("read", 9216), ("write", 3072)):
        result = evidence[stage]
        assert result["request_count"] == count
        for key in ("request", "completion"):
            path = ROOT / result[f"{key}_file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == result[f"{key}_sha256"]
            assert len(path.read_text(encoding="utf-8").splitlines()) == count
        assert len(result["flows"]) == (15 if stage == "read" else 6)
        for flow in result["flows"]:
            assert flow["completion_delta_cycles"] == (
                flow["mapped_completion_global_cycle"] - flow["p89_completion_global_cycle"]
            )


def test_p92_address_reuse_has_small_measured_timing_sensitivity() -> None:
    evidence = _evidence()
    assert evidence["changed_flow_count"] == 2
    assert evidence["completion_delta_min_cycles"] == -1
    assert evidence["completion_delta_max_cycles"] == 1
    assert evidence["completion_delta_mean_cycles"] == 0
    assert evidence["read"]["queue_retries"] == evidence["read"]["p89_queue_retries"] == 2648
    assert evidence["write"]["queue_retries"] == evidence["write"]["p89_queue_retries"] == 0
    deltas = [
        flow["completion_delta_cycles"]
        for stage in ("read", "write") for flow in evidence[stage]["flows"]
    ]
    assert sum(delta != 0 for delta in deltas) == 2
    assert sum(deltas) == 0


def test_p92_scope_does_not_claim_new_fixed_point_or_final_tensor_map() -> None:
    evidence = _evidence()
    assert "no event reinjection" in evidence["scope"]["coverage"]
    assert "not fed back" in evidence["limitations"][0]
    assert "not a compiler-generated" in evidence["limitations"][1]
    assert "fixed_point_cycles" not in evidence
    text = REPORT.read_text(encoding="utf-8")
    assert "没有回灌事件调度或形成新不动点" in text
    assert "不报告新makespan" in text
    assert "不是编译器或最终物理tensor分配" in text
