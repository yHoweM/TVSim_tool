from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import LOUT_MIXES, sweep_trace
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _is_dominated

ROOT = Path(__file__).resolve().parents[3]
P60 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"
P62 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto_full/qwen35_pcore_dtree_qos_pareto_full_v1.json"


def evidence() -> dict:
    return json.loads(P62.read_text(encoding="utf-8"))


def test_p62_full_grid_and_all_reproductions_are_exact() -> None:
    document = evidence()
    assert document["schema"] == "tvsim.qwen35_pcore_dtree_qos_pareto_full.v1"
    assert document["summary"]["rows_per_scenario"] == 24
    assert [len(scenario["results"]) for scenario in document["scenarios"]] == [24, 24, 24]
    assert {row["p_cores"] for row in document["scenarios"][0]["results"]} == {1, 2, 4, 8}
    assert {row["d_hardware"] for row in document["scenarios"][0]["results"]} == {"d4t8", "d8t8", "d8t16"}
    assert len(document["p60_reproduction"]) == 24
    assert len(document["p59_reproduction"]) == 6
    assert len(document["p61_reproduction"]) == 54
    assert all(
        abs(row[key]) < 1e-9
        for key in ("cycle_error_percent", "energy_error_percent")
        for group in ("p60_reproduction", "p59_reproduction", "p61_reproduction")
        for row in document[group]
    )


def test_p62_common_trace_and_same_hardware_qos() -> None:
    document = evidence()
    p60 = json.loads(P60.read_text(encoding="utf-8"))
    common_prefill = p60["prefill_anchor_summary"]["8"]["cycles_per_microbatch"]
    for scenario in document["scenarios"]:
        expected_trace = sweep_trace(LOUT_MIXES[scenario["lout_mix"]], 4, common_prefill)
        assert scenario["trace"] == [asdict(request) for request in expected_trace]
        for p in (1, 2, 4, 8):
            for d in ("d4t8", "d8t8", "d8t16"):
                prefix = f"p{p}_{d}"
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


def test_p62_pareto_and_selections_are_recomputed_from_rows() -> None:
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


def test_p62_lout_dependent_pareto_membership_and_stable_objectives() -> None:
    document = evidence()
    by_mix = {scenario["lout_mix"]: scenario for scenario in document["scenarios"]}
    expected_counts = {"short": 12, "mixed": 11, "long": 10}
    for mix, scenario in by_mix.items():
        selection = scenario["selection"]
        pareto = selection["area_energy_edp_tpot_throughput_pareto"]
        assert len(pareto) == expected_counts[mix]
        assert selection["lowest_energy_per_token"] == "p1_d4t8_fixed_prefill"
        assert selection["lowest_edp"] == "p1_d8t16_fixed_prefill"
        assert selection["smallest_audited_pd_area"] == "p1_d4t8_fixed_prefill"
        assert selection["highest_throughput"] == "p8_d4t8_p_only_fair"
        assert selection["lowest_p95_tpot"] == "p8_d4t8_p_only_fair"
        assert "p8_d4t8_fixed_prefill" not in pareto
    for mix in ("short", "mixed"):
        assert "p2_d4t8_fixed_prefill" in by_mix[mix]["selection"]["area_energy_edp_tpot_throughput_pareto"]
    assert "p2_d4t8_fixed_prefill" not in by_mix["long"]["selection"]["area_energy_edp_tpot_throughput_pareto"]
    assert "p4_d4t8_fixed_prefill" in by_mix["short"]["selection"]["area_energy_edp_tpot_throughput_pareto"]
    for mix in ("mixed", "long"):
        assert "p4_d4t8_fixed_prefill" not in by_mix[mix]["selection"]["area_energy_edp_tpot_throughput_pareto"]


def test_p62_area_energy_conservation_and_summary() -> None:
    document = evidence()
    for scenario in document["scenarios"]:
        for row in scenario["results"]:
            p_area = document["area_model"]["p"][str(row["p_cores"])]["total_mm2"]
            d_area = document["area_model"]["d"][row["d_hardware"]]["total_mm2"]
            assert row["audited_pd_area_mm2"] == pytest.approx(p_area + d_area)
            assert row["energy_j"] == pytest.approx(row["dynamic_energy_j"] + row["static_energy_j"])
    assert document["summary"]["selections"] == {
        scenario["scenario_id"]: scenario["selection"] for scenario in document["scenarios"]
    }
