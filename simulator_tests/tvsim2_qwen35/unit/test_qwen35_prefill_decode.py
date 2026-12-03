from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
P39 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/qwen35_prefill_energy_v1.json"
P42 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_decode_energy/qwen35_decode_energy_v1.json"
P47 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_shared_activation/qwen35_shared_activation_v1.json"
P48 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_decode/qwen35_prefill_decode_v1.json"


def _rows() -> dict[str, dict]:
    evidence = json.loads(P48.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_prefill_decode.v1"
    assert len(evidence["results"]) == 4
    return {row["configuration"]: row for row in evidence["results"]}


def test_p48_phase_timeline_is_continuous_and_has_exact_cycles() -> None:
    rows = _rows()
    for row in rows.values():
        timeline = row["timeline_cycles"]
        assert timeline["prefill_start"] == 0
        assert timeline["prefill_end"] == timeline["decode_start"] == row["prefill_cycles"]
        assert timeline["decode_end"] == timeline["total"] == row["total_cycles"]
        assert row["total_cycles"] == row["prefill_cycles"] + row["first_cached_decode_cycles"]
        assert row["ttft_proxy_s"] == pytest.approx(row["prefill_cycles"] / 500e6)
    assert rows["8p_d4_dtree_b8_lin1024_first_decode"]["first_cached_decode_cycles"] == 74751543
    assert rows["8p_d8_dtree_b8_lin1024_first_decode"]["first_cached_decode_cycles"] == 72408081
    assert rows["8p_d8_dtree_b8_lin1024_first_decode"]["total_cycles"] == 599962170


def test_p48_d_idle_and_p_idle_are_not_double_counted() -> None:
    rows = _rows()
    prefill = next(
        row for row in json.loads(P39.read_text(encoding="utf-8"))["results"]
        if row["configuration"] == "8p_full_h_broadcast_64GBps_2group"
    )
    p_only = next(
        row for row in json.loads(P42.read_text(encoding="utf-8"))["results"]
        if row["configuration"] == "8p_broadcast_64GBps"
    )
    d47 = {
        row["core_count"]: row for row in json.loads(P47.read_text(encoding="utf-8"))["results"]
        if row["batch"] == 8 and row["activation_model"] == "explicit"
    }
    for cores in (4, 8):
        d_row = rows[f"8p_d{cores}_dtree_b8_lin1024_first_decode"]
        p_row = rows[f"8p_d{cores}_p_only_b8_lin1024_first_decode"]
        d_power = d_row["d_idle_sram_and_tree_power_w"]
        assert d_row["energy_j"] == pytest.approx(
            prefill["energy_j"] + d_power * prefill["time_s"]
            + d47[cores]["energy_with_p8_idle_sram_leakage_j"]
        )
        assert p_row["energy_j"] == pytest.approx(
            prefill["energy_j"] + p_only["energy_j"]
            + d_power * (prefill["time_s"] + p_only["time_s"])
        )
        assert d_row["energy_breakdown_j"]["decode_d_idle_sram_and_tree"] == 0
        assert p_row["energy_breakdown_j"]["decode_d_idle_sram_and_tree"] > 0


def test_p48_edp_uses_total_energy_times_total_phase_time() -> None:
    for row in _rows().values():
        assert row["edp_j_s"] == pytest.approx(row["energy_j"] * row["time_to_second_token_s"])
        assert row["edp_per_batch_j_s"] == pytest.approx(row["edp_j_s"] / 8)
        comparison = row.get("comparison_vs_same_hardware_p_only")
        if comparison is not None:
            assert row["decode_mode"] == "dtree"
            assert "energy_reduction_percent" in comparison


def test_p48_summary_matches_four_audited_rows() -> None:
    evidence = json.loads(P48.read_text(encoding="utf-8"))
    rows = evidence["results"]
    assert evidence["summary"]["lowest_energy_configuration"] == min(rows, key=lambda row: row["energy_j"])["configuration"]
    assert evidence["summary"]["lowest_edp_configuration"] == min(rows, key=lambda row: row["edp_j_s"])["configuration"]
    assert evidence["summary"]["lowest_cycles_configuration"] == min(rows, key=lambda row: row["total_cycles"])["configuration"]
