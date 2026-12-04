from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json"
BASELINE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/anchors/d16_h1024.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p95_Qwen35_跨请求Decode权重共享合批_20261204.md"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P95 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p95_g1_exactly_reproduces_d16_anchor() -> None:
    evidence = _evidence()
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    first = evidence["results"][0]
    assert first["request_count_per_group"] == 1
    assert first["effective_batch"] == 8
    assert first["cycles"] == baseline["cycles"]
    assert first["dynamic_energy_j"] == baseline["dynamic_energy_j"]
    assert first["active_energy_j"] == baseline["active_energy_j"]
    assert first["dram_total_bytes"] == baseline["dram_total_bytes"]
    assert first["noc_leaf_bytes"] == baseline["noc_leaf_bytes"]
    assert first["area"]["total_mm2"] == baseline["area"]["total_mm2"]
    assert evidence["summary"]["g1_reproduces_p66"] is True


def test_p95_weights_shared_while_private_traffic_macs_and_buffers_scale() -> None:
    evidence = _evidence()
    first = evidence["results"][0]
    assert [row["request_count_per_group"] for row in evidence["results"]] == [1, 2, 4]
    for row in evidence["results"]:
        group = row["request_count_per_group"]
        assert row["effective_batch"] == 8 * group
        assert row["output_tokens_per_group_step"] == 8 * group
        assert row["dram_weight_bytes"] == first["dram_weight_bytes"]
        assert row["total_padded_macs"] == group * first["total_padded_macs"]
        for name, value in row["dram_private_bytes"].items():
            assert value == group * first["dram_private_bytes"][name]
        shared = row["shared_activation"]
        assert shared["bank_count"] == 4 * group
        assert shared["used_capacity_bytes"] == group * 224 * 1024
        assert shared["provisioned_capacity_bytes"] == group * 256 * 1024
        assert row["sram_organization"]["shared_activation_banks"] == 4 * group
        assert row["sram_organization"]["shared_activation_read_bytes_per_cycle"] == 256
        assert row["additional_shared_sram_banks_vs_g1"] == 4 * (group - 1)


def test_p95_group_timing_throughput_energy_and_mac_utilization_identities() -> None:
    evidence = _evidence()
    first = evidence["results"][0]
    for row in evidence["results"]:
        group = row["request_count_per_group"]
        assert row["serial_baseline"]["cycles"] == group * first["cycles"]
        assert row["speedup_vs_serial_g1"] == pytest.approx(group * first["cycles"] / row["cycles"])
        assert row["aggregate_output_tokens_per_second"] == pytest.approx(8 * group * 500e6 / row["cycles"])
        assert row["throughput_gain_vs_g1"] == pytest.approx(
            row["aggregate_output_tokens_per_second"] / first["aggregate_output_tokens_per_second"] - 1
        )
        assert row["dtree_mac_utilization"] == pytest.approx(
            row["total_padded_macs"] / (row["cycles"] * 64 * 16 * 16)
        )
        assert row["dynamic_energy_per_output_token_j"] == pytest.approx(row["dynamic_energy_j"] / (8 * group))
        assert row["dynamic_average_power_w"] == pytest.approx(row["dynamic_energy_j"] / row["time_s"])
        assert row["active_average_power_w"] == pytest.approx(row["active_energy_j"] / row["time_s"])
        dynamic_parts = sum(row["energy_breakdown_j"].values()) - row["energy_breakdown_j"]["sram_leakage"]
        assert dynamic_parts == pytest.approx(row["dynamic_energy_j"])
    assert evidence["results"][-1]["speedup_vs_serial_g1"] > 1


def test_p95_full_event_artifacts_conserve_weight_traffic_and_shared_stores() -> None:
    evidence = _evidence()
    first = evidence["results"][0]
    for row in evidence["results"]:
        artifact = json.loads((ROOT / row["artifact"]).read_text(encoding="utf-8"))
        event = artifact["event"]
        contract = artifact["traffic_contract"]
        assert event["operation_count"] == row["operation_count"]
        assert event["dram_weight_bytes"] == first["dram_weight_bytes"]
        assert event["dram_weight_bytes"] == 1024 * (
            contract["body_weight_kib"] + contract["lm_head_weight_kib"]
        )
        assert artifact["mac_audit"]["graph"]["total_padded"] == row["total_padded_macs"]
        assert artifact["mac_audit"]["independent"]["total"] == row["total_padded_macs"]
        assert sum(core["mac_count"] for core in event["per_core"]) == row["total_padded_macs"]
        shared = row["shared_activation"]
        assert event["shared_activation_read_bytes"] == shared["read_bytes"]
        assert event["shared_activation_write_bytes"] == shared["write_bytes"]
        assert sum(shared["bank_read_bytes"].values()) == shared["read_bytes"]
        assert sum(shared["bank_write_bytes"].values()) == shared["write_bytes"]


def test_p95_scope_excludes_async_service_qos_and_measured_power() -> None:
    evidence = _evidence()
    assert "G independent B8 requests" in evidence["scope"]["grouping"]
    assert "does not increase" in evidence["scope"]["buffer_cost"]
    assert "asynchronous arrivals" in evidence["scope"]["not_covered"]
    assert "No group-formation delay" in evidence["limitations"][1]
    assert "not measured" in evidence["limitations"][3]
    text = REPORT.read_text(encoding="utf-8")
    assert "不是mixed服务吞吐" in text
    assert "没有异步组批等待、完整Lout或QoS结论" in text
    assert "不是实测" in text
