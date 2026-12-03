from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_pcore_physical import P_SA_AREA_MM2_PER_CORE
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import LOUT_MIXES, sweep_trace
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _is_dominated

ROOT = Path(__file__).resolve().parents[3]
P60 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"
P63 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json"


def evidence() -> dict:
    return json.loads(P63.read_text(encoding="utf-8"))


def test_p63_anchor_coverage_held_out_and_sa1_reproduction() -> None:
    document = evidence()
    assert document["schema"] == "tvsim.qwen35_sa_count_dse.v1"
    assert document["event_anchor_coverage"] == {"prefill_sa2": 3, "decode_sa2_including_held_out": 57}
    assert document["summary"]["rows_per_scenario"] == 28
    assert [len(scenario["results"]) for scenario in document["scenarios"]] == [28, 28, 28]
    assert len(document["p62_sa1_reproduction"]) == 48
    assert all(
        abs(row[key]) < 1e-9
        for row in document["p62_sa1_reproduction"]
        for key in ("cycle_error_percent", "energy_error_percent")
    )
    assert len(document["validation"]) == 6
    for row in document["validation"]:
        anchors = document["decode_anchor_summary"][f"p{row['p_cores']}_sa2"]
        cycles = {int(history): anchor["cycles"] for history, anchor in anchors.items()}
        energy = {int(history): anchor["active_energy_j"] for history, anchor in anchors.items()}
        history = row["history_tokens"]
        assert row["predicted_cycles"] == pytest.approx(interpolate(cycles, history))
        assert row["predicted_active_energy_j"] == pytest.approx(interpolate(energy, history))
        assert abs(row["cycle_error_percent"]) < 1.0
        assert abs(row["energy_error_percent"]) < 1.0


def test_p63_sa2_preserves_work_and_traffic_but_not_ideal_2x() -> None:
    document = evidence()
    for p in (1, 4, 8):
        sa1 = document["prefill_anchor_summary"][f"p{p}_sa1"]
        sa2 = document["prefill_anchor_summary"][f"p{p}_sa2"]
        assert sa2["dram_bytes_per_microbatch"] == sa1["dram_bytes_per_microbatch"]
        assert sa2["dynamic_energy_j_per_microbatch"] == pytest.approx(sa1["dynamic_energy_j_per_microbatch"], rel=1e-12)
        assert sa2["cycles_per_microbatch"] >= 0.5 * sa1["cycles_per_microbatch"]
        for history in document["decode_anchor_summary"][f"p{p}_sa1"]:
            d1 = document["decode_anchor_summary"][f"p{p}_sa1"][history]
            d2 = document["decode_anchor_summary"][f"p{p}_sa2"][history]
            assert d2["dram_total_bytes"] == d1["dram_total_bytes"]
            assert d2["dynamic_energy_j"] == pytest.approx(d1["dynamic_energy_j"], rel=1e-12)
            assert d2["cycles"] >= 0.5 * d1["cycles"]
        assert document["summary"]["prefill_microbatch_speedup_sa2_over_sa1"][str(p)] <= 2.0
        assert document["summary"]["decode_h1024_speedup_sa2_over_sa1"][str(p)] <= 2.0


def test_p63_common_trace_and_same_hardware_qos() -> None:
    document = evidence()
    p60 = json.loads(P60.read_text(encoding="utf-8"))
    common_prefill = p60["prefill_anchor_summary"]["8"]["cycles_per_microbatch"]
    for scenario in document["scenarios"]:
        expected_trace = sweep_trace(LOUT_MIXES[scenario["lout_mix"]], 4, common_prefill)
        assert scenario["trace"] == [asdict(request) for request in expected_trace]
        for p in (1, 2, 4, 8):
            for sa in ((1, 2) if p in (1, 4, 8) else (1,)):
                for d in ("d4t8", "d8t16"):
                    prefix = f"p{p}_sa{sa}_{d}"
                    rows = [row for row in scenario["results"] if row["configuration"].startswith(prefix)]
                    assert len(rows) == 2
                    baseline = next(row for row in rows if row["configuration"] == f"{prefix}_p_only_fair")
                    for row in rows:
                        assert row["qos"]["p95_ttft_ratio_vs_same_hardware_p_only"] == pytest.approx(
                            row["p95_ttft_cycles"] / baseline["p95_ttft_cycles"]
                        )
                        assert row["qos"]["p95_tpot_ratio_vs_same_hardware_p_only"] == pytest.approx(
                            row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"]
                        )
                        assert row["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9


def test_p63_area_and_energy_conservation() -> None:
    document = evidence()
    for p in (1, 4, 8):
        sa1 = document["area_model"][f"p{p}_sa1"]
        sa2 = document["area_model"][f"p{p}_sa2"]
        assert sa2["sa_per_core"] == 2
        assert sa2["breakdown_mm2_per_core"]["sa_128x128"] == pytest.approx(
            2 * sa1["breakdown_mm2_per_core"]["sa_128x128"]
        )
        assert sa2["total_mm2"] == pytest.approx(sa1["total_mm2"] + p * P_SA_AREA_MM2_PER_CORE)
    for scenario in document["scenarios"]:
        for row in scenario["results"]:
            p_area = document["area_model"][f"p{row['p_cores']}_sa{row['sa_count']}"]["total_mm2"]
            assert row["p_area_mm2"] == pytest.approx(p_area)
            assert row["audited_pd_area_mm2"] == pytest.approx(p_area + row["d_area_mm2"])
            assert row["energy_j"] == pytest.approx(row["dynamic_energy_j"] + row["static_energy_j"])


def test_p63_pareto_and_objective_selections_match_rows() -> None:
    document = evidence()
    for scenario in document["scenarios"]:
        feasible = [row for row in scenario["results"] if row["qos"]["feasible"]]
        fixed = [row for row in feasible if row["configuration"].endswith("fixed_prefill")]
        selection = scenario["selection"]
        assert selection["area_energy_edp_tpot_throughput_pareto"] == [
            row["configuration"] for row in feasible
            if not any(_is_dominated(row, other) for other in feasible if other is not row)
        ]
        assert selection["fixed_pd_area_energy_edp_tpot_throughput_pareto"] == [
            row["configuration"] for row in fixed
            if not any(_is_dominated(row, other) for other in fixed if other is not row)
        ]
        assert selection["lowest_energy_per_token"] == min(
            feasible, key=lambda row: row["energy_per_output_token_j"]
        )["configuration"]
        assert selection["lowest_edp"] == min(feasible, key=lambda row: row["edp_j_s"])["configuration"]
        assert selection["lowest_p95_tpot"] == min(feasible, key=lambda row: row["p95_tpot_cycles"])["configuration"]
        assert selection["highest_throughput"] == max(
            feasible, key=lambda row: row["aggregate_output_tokens_per_second"]
        )["configuration"]
        assert selection["smallest_audited_pd_area"] == min(
            feasible,
            key=lambda row: (row["audited_pd_area_mm2"], row["energy_per_output_token_j"]),
        )["configuration"]
    assert document["summary"]["selections"] == {
        scenario["scenario_id"]: scenario["selection"] for scenario in document["scenarios"]
    }
