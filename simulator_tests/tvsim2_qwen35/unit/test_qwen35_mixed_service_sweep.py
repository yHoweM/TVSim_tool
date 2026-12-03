from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import POLICIES
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import (
    ARRIVAL_GAPS_PREFILL,
    LOUT_MIXES,
    sweep_trace,
)

ROOT = Path(__file__).resolve().parents[3]
P51 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_mixed_service_sweep/qwen35_mixed_service_sweep_v1.json"


def test_p51_trace_generator_has_uniform_arrivals_and_exact_louts() -> None:
    requests = sweep_trace((256, 512, 256, 1024), 4, 1000)
    assert [request.arrival_cycle for request in requests] == [0, 4000, 8000, 12000]
    assert [request.output_tokens for request in requests] == [256, 512, 256, 1024]
    assert ARRIVAL_GAPS_PREFILL == (0, 4, 32)
    assert set(LOUT_MIXES) == {"short", "mixed", "long"}


def test_p51_evidence_covers_nine_scenarios_and_twenty_seven_policies() -> None:
    evidence = json.loads(P51.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_mixed_service_sweep.v1"
    assert len(evidence["scenarios"]) == 9
    expected_ids = {
        f"{mix}_gap{gap}p" for mix in LOUT_MIXES for gap in ARRIVAL_GAPS_PREFILL
    }
    assert {scenario["scenario_id"] for scenario in evidence["scenarios"]} == expected_ids
    for scenario in evidence["scenarios"]:
        assert len(scenario["trace"]) == 4
        assert len(scenario["results"]) == 3
        assert {row["policy"] for row in scenario["results"]} == set(POLICIES)
        expected_louts = LOUT_MIXES[scenario["lout_mix"]]
        expected_steps = sum(lout - 1 for lout in expected_louts)
        for row in scenario["results"]:
            assert "events" not in row
            assert row["event_count"] == sum(expected_louts)
            assert row["cached_decode_steps"] == expected_steps
            assert row["output_tokens"] == 8 * sum(expected_louts)
            assert row["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9
            assert row["energy_j"] == pytest.approx(
                row["dynamic_energy_j"] + row["static_energy_j"]
            )
            assignment = row["decode_token_assignment"]
            assert assignment["P"] + assignment["D"] == expected_steps


def test_p51_winners_and_comparisons_are_derived_from_rows() -> None:
    evidence = json.loads(P51.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        rows = scenario["results"]
        winners = scenario["winners"]
        assert winners["throughput"] == max(
            rows, key=lambda row: row["aggregate_output_tokens_per_second"]
        )["policy"]
        assert winners["energy_per_token"] == min(
            rows, key=lambda row: row["energy_per_output_token_j"]
        )["policy"]
        assert winners["p95_ttft"] == min(rows, key=lambda row: row["p95_ttft_cycles"])["policy"]
        p_only = next(row for row in rows if row["policy"] == "p_only")
        fixed = next(row for row in rows if row["policy"] == "fixed_pd")
        for row in rows:
            assert row["comparison_vs_same_hardware_p_only"]["energy_reduction_percent"] == pytest.approx(
                100 * (1 - row["energy_j"] / p_only["energy_j"])
            )
            assert row["comparison_vs_fixed_pd"]["throughput_increase_percent"] == pytest.approx(
                100 * (
                    row["aggregate_output_tokens_per_second"]
                    / fixed["aggregate_output_tokens_per_second"] - 1
                )
            )


def test_p51_summary_counts_match_scenario_winners() -> None:
    evidence = json.loads(P51.read_text(encoding="utf-8"))
    scenarios = evidence["scenarios"]
    summary = evidence["summary"]
    assert summary["scenario_count"] == len(scenarios)
    for metric, counts in summary["winner_counts"].items():
        assert sum(counts.values()) == len(scenarios)
        for policy, count in counts.items():
            assert count == sum(scenario["winners"][metric] == policy for scenario in scenarios)
    assert summary["p_borrow_throughput_win_scenarios"] == [
        scenario["scenario_id"] for scenario in scenarios
        if scenario["winners"]["throughput"] == "p_borrow"
    ]
    assert summary["fixed_pd_energy_win_scenarios"] == [
        scenario["scenario_id"] for scenario in scenarios
        if scenario["winners"]["energy_per_token"] == "fixed_pd"
    ]
