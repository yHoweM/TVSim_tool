from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_topk_pareto import METRICS, P63, P66

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
EXPECTED_TOP8 = [
    "p1_sa1_d8t16_fixed_prefill",
    "p1_sa2_d8t16_fixed_prefill",
    "p1_sa1_d4t8_fixed_prefill",
    "p1_sa2_d4t8_fixed_prefill",
    "p8_sa2_d4t8_p_only_fair",
    "p2_sa1_d8t16_fixed_prefill",
    "p4_sa1_d16t16_fixed_prefill",
    "p4_sa1_d12t16_fixed_prefill",
]


@pytest.fixture(scope="module")
def evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P67 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p67_input_hashes_and_exact_pool_deduplication(evidence: dict) -> None:
    assert evidence["input_sha256"] == {
        "P63": hashlib.sha256(P63.read_bytes()).hexdigest(),
        "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
    }
    for scenario in evidence["scenarios"]:
        assert scenario["raw_rows"] == 36
        assert scenario["duplicate_rows"] == 2
        assert scenario["unique_candidates"] == 34
        assert scenario["robust_candidates"] == 34
        assert len(scenario["rows"]) == 34
        for row in scenario["rows"]:
            assert row["qos_feasible"]
            assert row["audited_pd_area_mm2"] <= 160


def test_p67_top8_balanced_roles_and_outside_control(evidence: dict) -> None:
    selection = evidence["selection"]
    assert selection["configurations"] == EXPECTED_TOP8
    assert selection["balanced_configuration"] == "p1_sa1_d8t16_fixed_prefill"
    assert selection["control_configuration"] == "p4_sa1_d8t16_fixed_prefill"
    assert selection["control_configuration"] not in EXPECTED_TOP8
    assert len(selection["mandatory_role_winners"]) == 5
    assert "p1_sa1_d4t8_p_only_fair" not in EXPECTED_TOP8
    assert "p8_sa2_d8t16_p_only_fair" not in EXPECTED_TOP8
    assert all(item["pareto_scenario_count"] == 3 for item in evidence["top8"])


def test_p67_objective_winners_and_ranks_match_rows(evidence: dict) -> None:
    for scenario in evidence["scenarios"]:
        rows = {row["configuration"]: row for row in scenario["rows"]}
        for metric in METRICS:
            reverse = metric == "aggregate_output_tokens_per_second"
            best_key = max if reverse else min
            best = best_key(row[metric] for row in rows.values())
            expected = {
                name for name in scenario["objective_winners"][metric]
                if rows[name][metric] == best
            }
            assert expected == set(scenario["objective_winners"][metric])
        for name, ranks in scenario["ranks"].items():
            assert set(ranks) == set(METRICS)
            assert all(1 <= rank <= 34 for rank in ranks.values())


def test_p67_resource_manifests_and_metric_tables(evidence: dict) -> None:
    for item in evidence["top8"]:
        manifest = item["manifest"]
        assert manifest["frequency_hz"] == 500_000_000
        assert manifest["service_shared_dram_bytes_per_cycle"] == 128
        assert manifest["p_sram_banks_per_core"] == 67
        assert manifest["d_tree_lanes"] == 64
        assert manifest["d_tree_pipeline_cycles"] == 7
        assert manifest["d_tree_ii"] == 1
        assert manifest["total_cores"] == manifest["p_cores"] + manifest["d_cores"]
        for scenario, metrics in item["metrics_by_scenario"].items():
            source = next(row for row in evidence["scenarios"] if row["lout_mix"] == scenario)
            row = next(row for row in source["rows"] if row["configuration"] == item["configuration"])
            for metric in METRICS:
                assert metrics[metric] == row[metric]
    manifests = {item["configuration"]: item["manifest"] for item in evidence["top8"]}
    assert manifests["p4_sa1_d12t16_fixed_prefill"]["d_sram_banks_total"] == 56
    assert manifests["p4_sa1_d16t16_fixed_prefill"]["d_sram_banks_total"] == 60


def test_p67_control_reproduces_p66(evidence: dict) -> None:
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        source = next(item for item in p66["scenarios"] if item["lout_mix"] == scenario["lout_mix"])
        row = next(
            row for row in source["results"]
            if row["configuration"] == "p4_d8t16_fixed_prefill"
        )
        control = evidence["control"]["metrics_by_scenario"][scenario["lout_mix"]]
        for metric in METRICS:
            assert control[metric] == pytest.approx(row[metric], rel=1e-9, abs=1e-12)
