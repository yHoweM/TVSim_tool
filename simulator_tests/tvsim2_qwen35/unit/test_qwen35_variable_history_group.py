from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_group/qwen35_variable_history_group_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p100_Qwen35_可变History双请求权重共享_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P100 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p100_variable_history_macs_and_private_traffic_are_additive() -> None:
    evidence = _evidence()
    result = evidence["result"]
    artifact = json.loads((ROOT / result["artifact"]).read_text(encoding="utf-8"))
    assert result["request_histories"] == [1024, 1152]
    expected_macs = sum(independent_dtree_macs(8, history)["total"] for history in (1024, 1152))
    assert result["total_padded_macs"] == expected_macs
    assert artifact["mac_audit"]["graph"]["total_padded"] == expected_macs
    assert sum(core["mac_count"] for core in artifact["event"]["per_core"]) == expected_macs
    for field, expected in artifact["expected_private_bytes"].items():
        assert result["dram_private_bytes"][field] == expected
        assert artifact["event"][field] == expected


def test_p100_weight_reuse_and_serial_baseline_identities() -> None:
    evidence = _evidence()
    result = evidence["result"]
    p95 = json.loads((ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json").read_text(encoding="utf-8"))
    assert result["dram_weight_bytes"] == p95["results"][0]["dram_weight_bytes"]
    assert result["speedup_vs_serial_g1"] == pytest.approx(result["serial_g1_baseline"]["cycles"] / result["cycles"])
    assert result["dynamic_energy_reduction_vs_serial_g1"] == pytest.approx(
        1 - result["dynamic_energy_j"] / result["serial_g1_baseline"]["dynamic_energy_j"]
    )
    assert result["dram_reduction_vs_serial_g1"] > 0
    assert result["dynamic_energy_reduction_vs_serial_g1"] > 0


def test_p100_real_event_and_physical_contract_are_consistent() -> None:
    evidence = _evidence()
    result = evidence["result"]
    artifact = json.loads((ROOT / result["artifact"]).read_text(encoding="utf-8"))
    assert artifact["event"]["operation_count"] == result["operation_count"]
    assert result["shared_activation"]["effective_batch"] == 16
    assert result["shared_activation"]["bank_count"] == 8
    assert result["sram_organization"]["shared_activation_read_bytes_per_cycle"] == 256
    assert result["dtree_mac_utilization"] == pytest.approx(
        result["total_padded_macs"] / (result["cycles"] * 64 * 16 * 16)
    )


def test_p100_scope_excludes_partial_tiles_and_full_service() -> None:
    evidence = _evidence()
    assert "both 128-token aligned" in evidence["scope"]["workload"]
    assert "partial KV tiles" in evidence["scope"]["not_covered"]
    assert "not asynchronous mixed-service throughput or QoS" in evidence["limitations"][2]
    text = REPORT.read_text(encoding="utf-8")
    assert "仅覆盖单步Decode" in text
    assert "不支持任意部分tile、G4或完整Lout成本外推" in text
    assert "P101" in text
