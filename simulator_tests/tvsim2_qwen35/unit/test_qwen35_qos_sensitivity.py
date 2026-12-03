from __future__ import annotations

import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.run_qwen35_qos_sensitivity import (
    TPOT_THRESHOLDS,
    TTFT_THRESHOLDS,
    select_feasible,
)

ROOT = Path(__file__).resolve().parents[3]
P52 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_qos_scheduler/qwen35_qos_scheduler_v1.json"
P53 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_qos_sensitivity/qwen35_qos_sensitivity_v1.json"


def _row(name: str, ttft: float, tpot: float, energy: float, throughput: float) -> dict:
    return {
        "configuration": name,
        "qos": {"p95_ttft_ratio_vs_p_only": ttft, "p95_tpot_ratio_vs_p_only": tpot},
        "energy_per_output_token_j": energy,
        "aggregate_output_tokens_per_second": throughput,
        "p95_tpot_cycles": tpot,
    }


def test_p53_selection_filters_both_qos_dimensions_before_optimizing() -> None:
    rows = [
        _row("baseline", 1.0, 1.0, 10, 50),
        _row("energy", 1.05, 1.10, 5, 49),
        _row("fast_but_late_ttft", 1.20, 0.95, 6, 60),
    ]
    strict = select_feasible(rows, 1.05, 1.10)
    assert strict["feasible_configurations"] == ["baseline", "energy"]
    assert strict["lowest_energy_per_token"] == "energy"
    assert strict["highest_throughput"] == "baseline"
    relaxed = select_feasible(rows, 1.20, 1.10)
    assert relaxed["highest_throughput"] == "fast_but_late_ttft"
    assert relaxed["lowest_p95_tpot"] == "fast_but_late_ttft"


def test_p53_has_thirty_cells_per_scenario_with_exact_threshold_grid() -> None:
    evidence = json.loads(P53.read_text(encoding="utf-8"))
    assert evidence["schema"] == "tvsim.qwen35_qos_sensitivity.v1"
    assert len(evidence["scenarios"]) == 3
    expected = {(ttft, tpot) for ttft in TTFT_THRESHOLDS for tpot in TPOT_THRESHOLDS}
    assert len(expected) == 30
    for scenario in evidence["scenarios"]:
        assert len(scenario["cells"]) == 30
        assert {(cell["ttft_limit"], cell["tpot_limit"]) for cell in scenario["cells"]} == expected
    assert evidence["summary"]["total_cells"] == 90


def test_p53_reproduces_p52_anchor_selection_exactly() -> None:
    source = json.loads(P52.read_text(encoding="utf-8"))
    evidence = json.loads(P53.read_text(encoding="utf-8"))
    for source_scenario in source["scenarios"]:
        scenario = next(
            item for item in evidence["scenarios"]
            if item["scenario_id"] == source_scenario["scenario_id"]
        )
        cell = next(
            cell for cell in scenario["cells"]
            if cell["ttft_limit"] == 1.05 and cell["tpot_limit"] == 1.10
        )
        for key in ("feasible_configurations", "lowest_energy_per_token", "highest_throughput", "lowest_p95_tpot"):
            assert cell[key] == source_scenario["selection"][key]


def test_p53_selection_counts_match_cells() -> None:
    evidence = json.loads(P53.read_text(encoding="utf-8"))
    for scenario in evidence["scenarios"]:
        cells = scenario["cells"]
        for objective, counts in scenario["selection_counts"].items():
            assert sum(counts.values()) == len(cells)
            for name, count in counts.items():
                assert count == sum(cell[objective] == name for cell in cells)
