from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import LOUT_MIXES, sweep_trace
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _is_dominated

ROOT = Path(__file__).resolve().parents[3]
P60 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"
P61 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto/qwen35_pcore_dtree_qos_pareto_v1.json"


def evidence() -> dict:
    return json.loads(P61.read_text(encoding="utf-8"))


def test_p61_has_54_rows_audited_d_sources_and_exact_reproduction() -> None:
    document = evidence()
    assert document["schema"] == "tvsim.qwen35_pcore_dtree_qos_pareto.v1"
    assert document["summary"]["rows_per_scenario"] == 18
    assert [len(scenario["results"]) for scenario in document["scenarios"]] == [18, 18, 18]
    assert len(document["p60_reproduction"]) == 18
    assert len(document["p59_reproduction"]) == 6
    assert all(
        abs(row[key]) < 1e-9
        for row in document["p60_reproduction"] + document["p59_reproduction"]
        for key in ("cycle_error_percent", "energy_error_percent")
    )
    sources = document["d_anchor_sources"]
    assert sources["d4t8"]["source"] == "P58"
    assert sources["d8t8"]["source"] == "P56"
    assert sources["d8t16"]["source"] == "P49"
    assert all(row["anchor_count"] == 17 for row in sources.values())


def test_p61_common_trace_and_same_hardware_qos() -> None:
    document = evidence()
    p60 = json.loads(P60.read_text(encoding="utf-8"))
    common_prefill = p60["prefill_anchor_summary"]["8"]["cycles_per_microbatch"]
    for scenario in document["scenarios"]:
        expected_trace = sweep_trace(LOUT_MIXES[scenario["lout_mix"]], 4, common_prefill)
        assert scenario["trace"] == [asdict(request) for request in expected_trace]
        for p in (1, 4, 8):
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


def test_p61_pareto_and_objective_selections_match_rows() -> None:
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


def test_p61_area_and_energy_conservation() -> None:
    document = evidence()
    for scenario in document["scenarios"]:
        for row in scenario["results"]:
            p_area = document["area_model"]["p"][str(row["p_cores"])]["total_mm2"]
            d_area = document["area_model"]["d"][row["d_hardware"]]["total_mm2"]
            assert row["p_area_mm2"] == pytest.approx(p_area)
            assert row["d_area_mm2"] == pytest.approx(d_area)
            assert row["audited_pd_area_mm2"] == pytest.approx(p_area + d_area)
            assert row["energy_j"] == pytest.approx(row["dynamic_energy_j"] + row["static_energy_j"])
    areas = document["d_anchor_sources"]
    assert areas["d4t8"]["d_area_mm2"] < areas["d8t8"]["d_area_mm2"] < areas["d8t16"]["d_area_mm2"]


def test_p61_energy_edp_split_and_pareto_are_stable_across_louts() -> None:
    document = evidence()
    pareto_sets = []
    for scenario in document["scenarios"]:
        selection = scenario["selection"]
        assert selection["lowest_energy_per_token"] == "p1_d4t8_fixed_prefill"
        assert selection["smallest_audited_pd_area"] == "p1_d4t8_fixed_prefill"
        assert selection["lowest_edp"] == "p1_d8t16_fixed_prefill"
        assert selection["highest_throughput"] == "p8_d4t8_p_only_fair"
        assert selection["lowest_p95_tpot"] == "p8_d4t8_p_only_fair"
        rows = {row["configuration"]: row for row in scenario["results"]}
        assert rows["p1_d4t8_fixed_prefill"]["energy_per_output_token_j"] < rows["p1_d8t16_fixed_prefill"]["energy_per_output_token_j"]
        assert rows["p1_d8t16_fixed_prefill"]["edp_j_s"] < rows["p1_d4t8_fixed_prefill"]["edp_j_s"]
        pareto_sets.append(selection["area_energy_edp_tpot_throughput_pareto"])
    assert pareto_sets[0] == pareto_sets[1] == pareto_sets[2]
    assert document["summary"]["selections"] == {
        scenario["scenario_id"]: scenario["selection"] for scenario in document["scenarios"]
    }
