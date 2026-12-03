from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import (
    compute_actions_per_core,
    local_sram_traffic_per_core,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import build_qwen35_prefill_graph

EVIDENCE = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/"
    "qwen35_prefill_energy_v1.json"
)


@lru_cache(maxsize=2)
def graph(mode: str):
    return build_qwen35_prefill_graph(vector_lanes=256, ffn_mode=mode)


@lru_cache(maxsize=1)
def evidence():
    return json.loads(EVIDENCE.read_text())


def rows_by_name():
    return {row["configuration"]: row for row in evidence()["results"]}


def test_p39_compute_actions_cover_linear_recurrence_and_vector_work() -> None:
    actions = compute_actions_per_core(graph("full_h"))
    assert actions["linear_fp8_macs"] == 7124222476288
    assert actions["gdn_recurrence_macs"] == 54760833024
    assert actions["fp32_vector_ops"] == 7549747200
    assert actions["fp32_exp_ops"] == 101449728
    assert actions["bf16_mul_ops"] == 1191182336
    assert actions["bf16_exp_recip_ops"] == 714407936
    assert compute_actions_per_core(graph("stream_downacc")) == actions


def test_p39_local_sram_traffic_and_downacc_delta_are_conserved() -> None:
    full = local_sram_traffic_per_core(graph("full_h"))
    stream = local_sram_traffic_per_core(graph("stream_downacc"))
    assert full == {"read_kib": 122685574, "write_kib": 64089606, "total_kib": 186775180}
    assert stream == {"read_kib": 147982470, "write_kib": 89124358, "total_kib": 237106828}
    assert stream["total_kib"] - full["total_kib"] == 48 * 1024 * 1024


def test_p39_energy_identity_breakdown_and_leakage_integration() -> None:
    for row in evidence()["results"]:
        assert row["energy_j"] == pytest.approx(sum(row["breakdown_j"].values()))
        assert row["edp_j_s"] == pytest.approx(row["energy_j"] * row["time_s"])
        assert row["edp_per_batch_j_s"] == pytest.approx(row["edp_j_s"] / row["core_count"])
        assert row["energy_per_batch_j"] == pytest.approx(row["energy_j"] / row["core_count"])
        expected_leakage = (
            row["core_count"]
            * (67 if "full_h" in row["configuration"] else 64)
            * 5.5983e-3
            * row["time_s"]
        )
        assert row["breakdown_j"]["sram_leakage"] == pytest.approx(expected_leakage)


def test_p39_broadcast_reduces_energy_and_edp_with_higher_power() -> None:
    rows = rows_by_name()
    broadcast = rows["8p_full_h_broadcast_64GBps"]
    unicast = rows["8p_full_h_unicast_64GBps"]
    assert broadcast["energy_j"] == pytest.approx(19.97471192616978)
    assert unicast["energy_j"] == pytest.approx(40.772035442229566)
    assert broadcast["average_modeled_power_w"] > unicast["average_modeled_power_w"]
    assert broadcast["energy_j"] < unicast["energy_j"]
    assert broadcast["edp_j_s"] < 0.08 * unicast["edp_j_s"]
    assert evidence()["summary"]["broadcast_energy_reduction_vs_unicast_percent"] == pytest.approx(51.0087938718)
    assert evidence()["summary"]["broadcast_edp_reduction_vs_unicast_percent"] == pytest.approx(92.6853537927)


def test_p39_full_h_and_dual_group_energy_edp_benefits() -> None:
    rows = rows_by_name()
    full = rows["8p_full_h_broadcast_64GBps"]
    stream = rows["8p_stream_downacc_broadcast_64GBps"]
    dual = rows["8p_full_h_broadcast_64GBps_2group"]
    assert full["energy_j"] < stream["energy_j"]
    assert full["edp_j_s"] < 0.71 * stream["edp_j_s"]
    assert dual["energy_j"] < full["energy_j"]
    assert dual["edp_j_s"] < full["edp_j_s"]
    assert full["breakdown_j"]["sram_read"] + full["breakdown_j"]["sram_write"] < (
        stream["breakdown_j"]["sram_read"] + stream["breakdown_j"]["sram_write"]
    )
    assert evidence()["summary"]["best_8p_edp_configuration"] == dual["configuration"]
    assert evidence()["summary"]["best_per_batch_edp_configuration"] == dual["configuration"]


def test_p39_zero_leakage_boundary_separates_dynamic_and_delay_energy() -> None:
    summary = evidence()["summary"]
    assert summary["zero_leakage_broadcast_energy_reduction_percent"] == pytest.approx(10.9222778093)
    assert summary["zero_leakage_full_h_energy_reduction_percent"] == pytest.approx(0.2182867288)
    assert summary["zero_leakage_dual_group_energy_reduction_percent"] == 0


def test_p39_ranking_is_stable_across_all_coefficient_sensitivities() -> None:
    scenarios: dict[str, list[dict]] = {}
    for row in evidence()["sensitivity"]:
        scenarios.setdefault(row["scenario"], []).append(row)
    assert len(scenarios) == 10
    for scenario, rows in scenarios.items():
        by_name = {row["configuration"]: row for row in rows}
        broadcast = by_name["8p_full_h_broadcast_64GBps"]
        unicast = by_name["8p_full_h_unicast_64GBps"]
        stream = by_name["8p_stream_downacc_broadcast_64GBps"]
        dual = by_name["8p_full_h_broadcast_64GBps_2group"]
        assert broadcast["energy_j"] < unicast["energy_j"], scenario
        assert broadcast["energy_j"] < stream["energy_j"], scenario
        assert dual["edp_j_s"] < broadcast["edp_j_s"], scenario
        assert dual["edp_j_s"] < unicast["edp_j_s"], scenario
        assert dual["edp_j_s"] < stream["edp_j_s"], scenario
