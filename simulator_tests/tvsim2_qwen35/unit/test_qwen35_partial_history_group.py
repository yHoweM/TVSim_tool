from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import GQA_HEAD_DIM, decode_softmax_cycles
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import (
    dtree_gemv_cycles,
    independent_dtree_macs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_partial_history_group/qwen35_partial_history_group_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p102_Qwen35_部分KVtile可变History_20261204.md"
HISTORIES = (1025, 1152)


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P102 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def graph() -> list[dict]:
    return build_dtree_partition_graph(
        batch=16,
        history_tokens=max(HISTORIES),
        trees_per_core=16,
        core_count=16,
        activation_model="explicit",
        request_histories=HISTORIES,
    )


def _tile8_ops(graph: list[dict], request: int, kind: str) -> list[dict]:
    result = []
    for op in graph:
        if op.get("dtree_request_index") != request or op["kind"] != kind:
            continue
        if kind == "kv_read":
            tile = op["kv_tile"]
        else:
            match = re.search(r"_t(\d+)(?:_|$)", op["name"])
            tile = int(match.group(1)) if match and "_current" not in op["name"] else None
        if tile == 8:
            result.append(op)
    return result


def test_p102_macs_weights_and_private_traffic_are_conserved() -> None:
    evidence = _evidence()
    result = evidence["result"]
    artifact = json.loads((ROOT / result["artifact"]).read_text(encoding="utf-8"))
    expected_macs = sum(independent_dtree_macs(8, history)["total"] for history in HISTORIES)
    assert result["request_histories"] == list(HISTORIES)
    assert result["total_padded_macs"] == expected_macs
    assert artifact["mac_audit"]["graph"]["total_padded"] == expected_macs
    assert sum(core["mac_count"] for core in artifact["event"]["per_core"]) == expected_macs
    assert tuple(artifact["expected_private_bytes"]) == (
        "dram_x_bytes",
        "dram_state_read_bytes",
        "dram_kv_read_bytes",
        "dram_write_bytes",
    )
    for field, expected in artifact["expected_private_bytes"].items():
        assert result["dram_private_bytes"][field] == expected
        assert artifact["event"][field] == expected
    p95 = json.loads((ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json").read_text(encoding="utf-8"))
    assert result["dram_weight_bytes"] == p95["results"][0]["dram_weight_bytes"]


def test_p102_short_and_long_tile8_shapes_durations_and_ports(graph: list[dict]) -> None:
    for request, tokens in enumerate((1, 128)):
        kv_ops = _tile8_ops(graph, request, "kv_read")
        qk_ops = _tile8_ops(graph, request, "decode_gqa_qk")
        softmax_ops = _tile8_ops(graph, request, "decode_gqa_softmax")
        pv_ops = _tile8_ops(graph, request, "decode_gqa_pv")
        assert kv_ops and qk_ops and softmax_ops and pv_ops
        for op in kv_ops:
            assert op["kv_tokens"] == tokens
            assert op["external_transfer_kib"] == pytest.approx(2 * tokens * GQA_HEAD_DIM / 1024)
            traffic = next(item for item in op["extra_port_traffic"] if item["reason"] == "gqa_kv_port")
            assert traffic["write_kib"] == pytest.approx(op["external_transfer_kib"])
        for op in qk_ops:
            assert op["gemm_n"] == tokens
            assert op["mac_count"] == tokens * op["gemm_k"]
            assert op["duration"] == dtree_gemv_cycles(tokens, op["gemm_k"], 1, 16)
            reads = {item["reason"]: item for item in op["extra_port_traffic"]}
            assert reads["gqa_k_port"]["read_kib"] == pytest.approx(tokens * GQA_HEAD_DIM / 1024)
            assert reads["gqa_score_port"]["write_kib"] == pytest.approx(tokens * 2 / 1024)
        for op in softmax_ops:
            assert op["duration"] == decode_softmax_cycles(tokens)
            traffic = next(item for item in op["extra_port_traffic"] if item["reason"] == "gqa_score_port")
            assert traffic["read_kib"] == pytest.approx(tokens * 2 / 1024)
            assert traffic["write_kib"] == pytest.approx(tokens / 1024)
        for op in pv_ops:
            assert op["gemm_k"] == tokens
            assert op["mac_count"] == tokens * op["gemm_n"]
            assert op["duration"] == dtree_gemv_cycles(op["gemm_n"], tokens, 1, 16)
            reads = {item["reason"]: item for item in op["extra_port_traffic"]}
            assert reads["gqa_v_port"]["read_kib"] == pytest.approx(tokens * 128 / 1024)
            assert reads["gqa_context_port"]["read_kib"] == pytest.approx(tokens / 1024)


def test_p102_partial_tile_audit_and_physical_contract(graph: list[dict]) -> None:
    evidence = _evidence()
    result = evidence["result"]
    artifact = json.loads((ROOT / result["artifact"]).read_text(encoding="utf-8"))
    audit = result["partial_tile_audit"]
    assert audit["tile_index"] == 8
    assert set(audit["short_request_token_histogram"]) == {"1"}
    assert set(audit["long_request_token_histogram"]) == {"128"}
    expected_counts = Counter()
    for kind in ("kv_read", "decode_gqa_qk", "decode_gqa_softmax", "decode_gqa_pv"):
        expected_counts[kind] = len(_tile8_ops(graph, 0, kind)) + len(_tile8_ops(graph, 1, kind))
    assert audit["operation_counts"] == dict(expected_counts)
    assert artifact["event"]["operation_count"] == result["operation_count"]
    assert result["shared_activation"]["effective_batch"] == 16
    assert result["shared_activation"]["bank_count"] == 8
    assert result["sram_organization"]["shared_activation_read_bytes_per_cycle"] == 256
    assert "one serialized 256-B/cycle" in result["shared_activation"]["transport"]
    assert result["speedup_vs_serial_g1"] == pytest.approx(result["serial_g1_baseline"]["cycles"] / result["cycles"])
    assert result["dynamic_energy_reduction_vs_serial_g1"] > 0
    assert result["dram_reduction_vs_serial_g1"] > 0
    assert 0 < result["cycle_ratio_vs_same_history_g2_max"] <= 1


def test_p102_scope_does_not_claim_complete_arbitrary_history_mapping() -> None:
    evidence = _evidence()
    assert "one token" in evidence["scope"]["workload"]
    assert "full arbitrary-history cost map" in evidence["scope"]["not_covered"]
    assert "not a complete arbitrary-history interpolation map" in evidence["limitations"][0]
    text = REPORT.read_text(encoding="utf-8")
    assert "一个部分tile history对证明机制，不构成完整任意history成本映射" in text
    assert "P103" in text
