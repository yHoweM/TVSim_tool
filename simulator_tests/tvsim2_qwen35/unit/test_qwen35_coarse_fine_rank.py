from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_coarse_fine_rank/qwen35_coarse_fine_rank_v1.json"
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P68 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p68_covers_top8_and_control_with_five_distinct_paths(evidence: dict) -> None:
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    represented = {
        name for names in evidence["represented_configurations"].values() for name in names
    }
    assert represented == set(p67["selection"]["configurations"]) | {
        p67["selection"]["control_configuration"]
    }
    assert len(evidence["represented_configurations"]) == 5
    assert len(evidence["results"]) == 10
    assert {row["history_tokens"] for row in evidence["results"]} == {1089, 1985}


def test_p68_input_hashes_and_actual_paths(evidence: dict) -> None:
    for relative, expected in evidence["input_sha256"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    for row in evidence["results"]:
        assert (ROOT / row["actual_path"]).is_file()


def test_p68_errors_and_edp_are_recomputed(evidence: dict) -> None:
    for row in evidence["results"]:
        for metric in ("cycles", "active_energy_j", "decode_local_edp_j_s"):
            expected = 100 * (row["predicted"][metric] / row["actual"][metric] - 1)
            assert row["error_percent"][metric] == pytest.approx(expected)
        assert row["actual"]["decode_local_edp_j_s"] == pytest.approx(
            row["actual"]["cycles"] / 500e6 * row["actual"]["active_energy_j"]
        )
    summary = evidence["summary"]
    assert summary["max_abs_cycle_error_percent"] < 0.02
    assert summary["max_abs_active_energy_error_percent"] < 0.01
    assert summary["max_abs_decode_local_edp_error_percent"] < 0.02


def test_p68_rankings_are_preserved(evidence: dict) -> None:
    assert len(evidence["rankings"]) == 6
    for row in evidence["rankings"]:
        assert row["coarse_order"] == row["fine_order"]
        assert row["spearman"] == 1.0
        assert row["pairwise_inversions"] == 0
        assert row["top1_retained"]
        assert row["top3_retention"] == 1.0


def test_p68_scope_does_not_overclaim_fine_backend_coverage(evidence: dict) -> None:
    assert evidence["schema"] == "tvsim.qwen35_coarse_fine_rank.v1"
    assert "single-step" in evidence["limitations"][0]
    assert "No new BookSim2" in evidence["limitations"][3]
    assert "no independent decode anchor" in evidence["scope"]["control_note"]
