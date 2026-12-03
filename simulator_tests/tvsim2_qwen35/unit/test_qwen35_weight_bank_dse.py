from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_pcore_physical import P_SRAM_BANKS_PER_CORE
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import GraphBuilder, add_port

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_weight_bank_dse/qwen35_weight_bank_dse_v1.json"


def _weight_pair(external: bool = True):
    builder = GraphBuilder()
    for index in range(2):
        metadata = (
            {"external_transfer_kib": 16, "external_direction": "read", "weight_k_dim": 128}
            if external else {}
        )
        kind = "ffn_down" if external else "unit_sa"
        op = builder.add(f"Weight{index}", "sa", 128, kind, **metadata)
        add_port(builder.ops[op], 64, 16, 0, "weight_port")
    return builder.ops


def test_weight_bank_mapping_default_and_single_bank_are_unchanged():
    default = schedule_global_gdn(_weight_pair(), core_count=1)
    explicit = schedule_global_gdn(
        _weight_pair(), core_count=1, weight_bank_base=64, weight_banks=(64,)
    )
    assert explicit["makespan_cycles_per_gdn_layer"] == default["makespan_cycles_per_gdn_layer"]
    assert explicit["dram_total_bytes"] == default["dram_total_bytes"]
    with pytest.raises(ValueError, match="requires both"):
        schedule_global_gdn(_weight_pair(), core_count=1, weight_bank_base=64)


def test_second_weight_bank_relieves_only_the_shared_port():
    one = schedule_global_gdn(
        _weight_pair(external=False), core_count=1, sa_count=2, weight_bank_base=64, weight_banks=(64,)
    )
    two = schedule_global_gdn(
        _weight_pair(external=False), core_count=1, sa_count=2, weight_bank_base=64, weight_banks=(64, 67)
    )
    assert one["makespan_cycles_per_gdn_layer"] == 256
    assert two["makespan_cycles_per_gdn_layer"] == 128
    assert two["dram_total_bytes"] == one["dram_total_bytes"]
    assert two["noc_leaf_bytes"] == one["noc_leaf_bytes"]


@pytest.mark.skipif(not EVIDENCE.is_file(), reason="P64 evidence has not been generated")
def test_p64_coverage_work_conservation_and_area():
    document = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert document["schema"] == "tvsim.qwen35_weight_bank_dse.v1"
    assert len(document["results"]) == 24
    assert len(document["comparisons"]) == 24
    for phase in ("prefill", "decode"):
        rows = [row for row in document["results"] if row["phase"] == phase]
        for p in (1, 4, 8):
            for sa in (1, 2):
                one = next(row for row in rows if row["p_cores"] == p and row["sa_count"] == sa and row["weight_bank_count"] == 1)
                two = next(row for row in rows if row["p_cores"] == p and row["sa_count"] == sa and row["weight_bank_count"] == 2)
                assert two["event"]["dram_total_bytes"] == one["event"]["dram_total_bytes"]
                assert two["event"]["noc_leaf_bytes"] == one["event"]["noc_leaf_bytes"]
                assert two["dynamic_energy_j"] == pytest.approx(one["dynamic_energy_j"], rel=1e-12)
                assert two["p_area_mm2"] > one["p_area_mm2"]
                assert two["sram_banks_per_core"] == P_SRAM_BANKS_PER_CORE + 1
                assert two["energy_j"] == pytest.approx(two["dynamic_energy_j"] + two["energy"]["breakdown_j"]["sram_leakage"])
                assert two["edp_j_s"] == pytest.approx(two["energy"]["edp_j_s"])


@pytest.mark.skipif(not EVIDENCE.is_file(), reason="P64 evidence has not been generated")
def test_p64_summary_recomputes_from_event_cycles():
    document = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    rows = document["results"]
    for phase in ("prefill", "decode"):
        for p in (1, 4, 8):
            summary = document["summary"][phase][str(p)]
            for sa in (1, 2):
                one = next(row for row in rows if row["phase"] == phase and row["p_cores"] == p and row["sa_count"] == sa and row["weight_bank_count"] == 1)
                two = next(row for row in rows if row["phase"] == phase and row["p_cores"] == p and row["sa_count"] == sa and row["weight_bank_count"] == 2)
                assert summary[f"wb2_speedup_sa{sa}"] == pytest.approx(one["cycles"] / two["cycles"])
            for banks in (1, 2):
                one = next(row for row in rows if row["phase"] == phase and row["p_cores"] == p and row["sa_count"] == 1 and row["weight_bank_count"] == banks)
                two = next(row for row in rows if row["phase"] == phase and row["p_cores"] == p and row["sa_count"] == 2 and row["weight_bank_count"] == banks)
                assert summary[f"sa2_speedup_wb{banks}"] == pytest.approx(one["cycles"] / two["cycles"])
