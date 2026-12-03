from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_pcore_physical import audited_p_area
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import compute_actions_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import build_qwen35_prefill_graph
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import LOUT_MIXES, sweep_trace
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _is_dominated

ROOT = Path(__file__).resolve().parents[3]
P60 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"


def evidence() -> dict:
    return json.loads(P60.read_text(encoding="utf-8"))


def test_p60_prefill_lm_head_covers_full_vocabulary_for_every_p_count() -> None:
    for p_cores in (1, 2, 4, 8):
        graph = build_qwen35_prefill_graph(
            group_buffers=2,
            lm_head_core_count=p_cores,
            lm_head_active_batch=p_cores,
        )
        lm = [op for op in graph if op["kind"] == "lm_head"]
        gather = next(op for op in graph if op["kind"] == "lm_head_gather")
        assert len(lm) == (1940 + p_cores - 1) // p_cores
        assert gather["external_transfer_kib"] == 4 * p_cores
        assert all(op["gemm_m"] == p_cores for op in lm)
        assert all(op["physical_vocab_tiles"] == p_cores * len(lm) for op in lm)
        lm_actions = compute_actions_per_core(lm)
        assert lm_actions["linear_fp8_macs"] == len(lm) * 512 * 1024 * p_cores
        assert p_cores * len(lm) >= 1940
        assert p_cores * (len(lm) - 1) < 1940


def test_p60_area_proxy_is_explicit_and_scales_with_p_cores() -> None:
    calibrations = load_physical_calibrations(ROOT)
    rows = {p: audited_p_area(p, calibrations) for p in (1, 2, 4, 8)}
    for p, row in rows.items():
        assert row["sram_banks_per_core"] == 67
        assert row["sa_per_core"] == 1
        assert row["total_mm2"] == pytest.approx(p * row["per_core_mm2"])
        assert row["breakdown_mm2_per_core"]["sram"] == pytest.approx(
            67 * calibrations.sram_bank_area_mm2
        )
    assert rows[1]["total_mm2"] < rows[2]["total_mm2"] < rows[4]["total_mm2"] < rows[8]["total_mm2"]


def test_p60_anchor_coverage_and_microbatch_conservation() -> None:
    document = evidence()
    assert document["schema"] == "tvsim.qwen35_pcore_microbatch_dse.v1"
    assert document["event_anchor_coverage"] == {"prefill": 3, "decode_including_held_out": 57}
    for p in (1, 2, 4, 8):
        prefill = document["prefill_anchor_summary"][str(p)]
        passes = 8 // p
        assert prefill["sequential_microbatches_per_b8_phase"] == passes
        assert prefill["b8_cycles"] == passes * prefill["cycles_per_microbatch"]
        assert prefill["b8_dram_bytes"] == passes * prefill["dram_bytes_per_microbatch"]
        assert prefill["b8_dynamic_energy_j"] == pytest.approx(
            passes * prefill["dynamic_energy_j_per_microbatch"]
        )
        assert len(document["decode_anchor_summary"][str(p)]) == len(document["anchor_histories"])


def test_p60_held_out_predictions_match_anchor_interpolation() -> None:
    document = evidence()
    assert len(document["validation"]) == 8
    for row in document["validation"]:
        p = str(row["p_cores"])
        anchors = document["decode_anchor_summary"][p]
        cycles = {int(history): anchor["cycles"] for history, anchor in anchors.items()}
        energy = {int(history): anchor["active_energy_j"] for history, anchor in anchors.items()}
        history = row["history_tokens"]
        assert row["predicted_cycles"] == pytest.approx(interpolate(cycles, history))
        assert row["predicted_active_energy_j"] == pytest.approx(interpolate(energy, history))
        assert abs(row["cycle_error_percent"]) < 1.0
        assert abs(row["energy_error_percent"]) < 1.0


def test_p60_common_trace_qos_and_p59_reproduction() -> None:
    document = evidence()
    common_prefill = document["prefill_anchor_summary"]["8"]["cycles_per_microbatch"]
    for scenario in document["scenarios"]:
        assert len(scenario["results"]) == 8
        expected_trace = sweep_trace(LOUT_MIXES[scenario["lout_mix"]], 4, common_prefill)
        assert scenario["trace"] == [asdict(request) for request in expected_trace]
        for p in (1, 2, 4, 8):
            rows = [row for row in scenario["results"] if row["p_cores"] == p]
            baseline = next(row for row in rows if row["configuration"] == f"p{p}_p_only_fair")
            for row in rows:
                assert row["qos"]["p95_ttft_ratio_vs_same_hardware_p_only"] == pytest.approx(
                    row["p95_ttft_cycles"] / baseline["p95_ttft_cycles"]
                )
                assert row["qos"]["p95_tpot_ratio_vs_same_hardware_p_only"] == pytest.approx(
                    row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"]
                )
                assert row["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9
    assert all(
        abs(row[key]) < 1e-9
        for row in document["p8_p59_short_reproduction"]
        for key in ("cycle_error_percent", "energy_error_percent")
    )


def test_p60_pareto_and_objective_selections_match_rows() -> None:
    document = evidence()
    for scenario in document["scenarios"]:
        feasible = [row for row in scenario["results"] if row["qos"]["feasible"]]
        fixed = [row for row in feasible if row["configuration"].endswith("fixed_prefill")]
        expected = [
            row["configuration"] for row in feasible
            if not any(_is_dominated(row, other) for other in feasible if other is not row)
        ]
        expected_fixed = [
            row["configuration"] for row in fixed
            if not any(_is_dominated(row, other) for other in fixed if other is not row)
        ]
        selection = scenario["selection"]
        assert selection["area_energy_edp_tpot_throughput_pareto"] == expected
        assert selection["fixed_pd_area_energy_edp_tpot_throughput_pareto"] == expected_fixed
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
