from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_decode_energy import (
    decode_compute_actions_per_core,
    decode_local_sram_traffic_per_core,
)
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import build_qwen35_decode_graph

EVIDENCE = Path("model_validation/evidence/tvsim2_qwen35/qwen35_decode_energy/qwen35_decode_energy_v1.json")


def energy_evidence():
    return json.loads(EVIDENCE.read_text())


def test_p42_compute_actions_and_local_sram_bytes_are_exact() -> None:
    ops = build_qwen35_decode_graph(batch=8, history_tokens=1024)
    actions = decode_compute_actions_per_core(ops)
    assert actions["linear_fp8_macs"] == 6985678848
    assert actions["gdn_recurrence_macs"] == 37748736
    assert actions["lm_head_fp8_macs"] == 1019215872
    assert actions["linear_fp8_macs"] + actions["gdn_recurrence_macs"] == 7023427584
    traffic = decode_local_sram_traffic_per_core(ops)
    assert traffic == {
        "read_bytes": 7433191424,
        "write_bytes": 7220528512,
        "total_bytes": 14653719936,
    }
    # Every softmax rescale accounts one 256-element BF16 Oacc read and write.
    oacc = [
        traffic for op in ops if op["kind"] == "decode_gqa_softmax"
        for traffic in op["extra_port_traffic"] if traffic["reason"] == "gqa_oacc_port"
    ]
    assert len(oacc) == 1152
    assert {item["read_kib"] for item in oacc} == {0.5}
    assert {item["write_kib"] for item in oacc} == {0.5}


def test_p42_all_energy_edp_and_traffic_identities() -> None:
    evidence = energy_evidence()
    assert len(evidence["results"]) == 20
    assert len(evidence["sensitivity"]) == 200
    for row in evidence["results"]:
        assert sum(row["breakdown_j"].values()) == pytest.approx(row["energy_j"], rel=1e-12)
        assert row["edp_j_s"] == pytest.approx(row["energy_j"] * row["time_s"], rel=1e-12)
        assert row["energy_per_batch_j"] == pytest.approx(row["energy_j"] / row["core_count"], rel=1e-12)
        assert row["edp_per_batch_j_s"] == pytest.approx(row["edp_j_s"] / row["core_count"], rel=1e-12)
        assert row["average_modeled_power_w"] == pytest.approx(row["energy_j"] / row["time_s"], rel=1e-12)
        noc = sum(value for name, value in row["breakdown_j"].items() if name.startswith("noc_"))
        assert noc / row["energy_j"] == pytest.approx(row["noc_energy_share"], rel=1e-12)
        assert row["physical_banks_per_core"] == 67


def test_p40_broadcast_fifo_and_zero_leakage_energy_conclusions() -> None:
    evidence = energy_evidence()
    rows = {row["configuration"]: row for row in evidence["results"]}
    broadcast = rows["8p_broadcast_64GBps"]
    unicast = rows["8p_unicast_64GBps"]
    fifo16 = rows["8p_broadcast_64GBps_fifo16"]
    assert broadcast["energy_j"] == pytest.approx(0.9575465520103645)
    assert 100 * (1 - broadcast["energy_j"] / unicast["energy_j"]) == pytest.approx(72.9895081539513)
    assert 100 * (1 - broadcast["edp_j_s"] / unicast["edp_j_s"]) == pytest.approx(95.81537878496789)
    assert 100 * (fifo16["energy_j"] / broadcast["energy_j"] - 1) == pytest.approx(37.81602886161264)
    best = evidence["summary"]["p40_best_8p_edp_by_sensitivity"]
    assert set(best.values()) == {"8p_broadcast_128GBps"}
    assert evidence["summary"]["p40_zero_leakage_broadcast_energy_reduction_percent"] == pytest.approx(32.54260553678744)


def test_p41_b4_edp_knee_and_zero_leakage_boundary() -> None:
    evidence = energy_evidence()
    rows = {row["configuration"]: row for row in evidence["results"]}
    b4 = rows["first_b4_lin1024"]
    b8 = rows["first_b8_lin1024"]
    assert b8["energy_per_batch_j"] < b4["energy_per_batch_j"]
    assert b4["edp_per_batch_j_s"] < b8["edp_per_batch_j_s"]
    best = evidence["summary"]["p41_best_first_lin1024_per_batch_edp_by_sensitivity"]
    assert best["nominal"] == "first_b4_lin1024"
    assert best["sram_leakage_0"] == "first_b8_lin1024"
    assert sum(value == "first_b4_lin1024" for value in best.values()) == 9


def test_p42_context_growth_energy_remains_small_but_kv_energy_doubles() -> None:
    evidence = energy_evidence()
    summary = evidence["summary"]
    assert summary["p41_b8_first_to_last_energy_growth_percent"] == pytest.approx(0.859486373095919)
    assert summary["p41_b8_first_to_last_edp_growth_percent"] == pytest.approx(2.341021477590677)
    assert summary["p41_b8_first_to_last_kv_transport_energy_growth_percent"] == pytest.approx(99.74600785494228)
    assert summary["p41_b8_first_kv_transport_energy_share"] == pytest.approx(0.0018625308608710815)
    assert summary["p41_b8_last_kv_transport_energy_share"] == pytest.approx(0.0036886277864772725)
