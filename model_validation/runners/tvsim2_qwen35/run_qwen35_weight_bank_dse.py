"""P64: one/two physical weight banks versus one/two SA slots.

This is a mechanism-level Prefill/Decode DSE, not a multi-request QoS sweep.
The second bank adds one 64-KiB SRAM macro and its leakage; DRAM, NoC and DMA
resources and all action/byte counts stay unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_energy import (
    decode_compute_actions_per_core,
    decode_local_sram_traffic_per_core,
    evaluate_decode_energy,
)
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import build_qwen35_decode_graph
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_pcore_physical import audited_p_area
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import (
    compute_actions_per_core,
    evaluate_prefill_energy,
    local_sram_traffic_per_core,
    sensitivity_configs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import build_qwen35_prefill_graph
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import traffic_contract as decode_traffic_contract

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_weight_bank_dse/qwen35_weight_bank_dse_v1.json"
P_COUNTS = (1, 4, 8)
SA_COUNTS = (1, 2)
BANK_COUNTS = (1, 2)
BASELINE_BANKS = 67
HISTORY = 1024


def _write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _event(graph: list[dict[str, Any]], p_cores: int, sa_count: int, bank_count: int, prefill: bool) -> dict[str, Any]:
    return schedule_global_gdn(
        graph,
        core_count=p_cores,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
        dram_arbitration="round_robin",
        sa_count=sa_count,
        weight_bank_base=64 if prefill else 48,
        weight_banks=(64, 67)[:bank_count] if prefill else (48, 67)[:bank_count],
    )


def _row(phase: str, p_cores: int, sa_count: int, bank_count: int, nominal, calibrations) -> dict[str, Any]:
    checkpoint = OUTPUT.parent / "anchors" / f"{phase}_p{p_cores}_sa{sa_count}_wb{bank_count}.json"
    if checkpoint.is_file():
        return json.loads(checkpoint.read_text(encoding="utf-8"))
    banks = BASELINE_BANKS + bank_count - 1
    area = audited_p_area(p_cores, calibrations, sa_count, banks)
    if phase == "prefill":
        graph = build_qwen35_prefill_graph(
            vector_lanes=256,
            group_buffers=2,
            ffn_mode="full_h",
            lm_head_core_count=p_cores,
            lm_head_active_batch=p_cores,
        )
    else:
        graph = build_qwen35_decode_graph(batch=p_cores, history_tokens=HISTORY)
    event = _event(graph, p_cores, sa_count, bank_count, phase == "prefill")
    cycles = event["makespan_cycles_per_gdn_layer"]
    case = {
        "configuration": f"{phase}_p{p_cores}_sa{sa_count}_wb{bank_count}",
        "core_count": p_cores,
        "physical_capacity": {"banks": banks, "capacity_kib": banks * 64},
        "modeled_first_token_cycles": cycles,
        "modeled_decode_step_cycles": cycles,
        **event,
    }
    if phase == "prefill":
        energy = evaluate_prefill_energy(
            case, compute_actions_per_core(graph), local_sram_traffic_per_core(graph), nominal
        )
    else:
        case.update({
            "batch": p_cores,
            "history_tokens": HISTORY,
            "traffic_contract_per_core": decode_traffic_contract(graph),
        })
        energy = evaluate_decode_energy(
            case,
            decode_compute_actions_per_core(graph),
            decode_local_sram_traffic_per_core(graph),
            nominal,
            physical_banks_per_core=banks,
        )
    row = {
        "phase": phase,
        "p_cores": p_cores,
        "sa_count": sa_count,
        "weight_bank_count": bank_count,
        "sram_banks_per_core": banks,
        "cycles": cycles,
        "energy_j": energy["energy_j"],
        "dynamic_energy_j": energy["energy_j"] - energy["breakdown_j"]["sram_leakage"],
        "edp_j_s": energy["edp_j_s"],
        "p_area_mm2": area["total_mm2"],
        "event": event,
        "energy": energy,
        "area": area,
    }
    _write(OUTPUT.parent / "anchors" / f"{phase}_p{p_cores}_sa{sa_count}_wb{bank_count}.json", row)
    print(f"{phase} P{p_cores} SA{sa_count} WB{bank_count}: cycles={cycles}", flush=True)
    return row


def _map(rows: list[dict[str, Any]], phase: str, p_cores: int, sa_count: int, bank_count: int) -> dict[str, Any]:
    return next(
        row for row in rows
        if row["phase"] == phase and row["p_cores"] == p_cores
        and row["sa_count"] == sa_count and row["weight_bank_count"] == bank_count
    )


def main() -> None:
    nominal = sensitivity_configs()["nominal"]
    calibrations = load_physical_calibrations(ROOT)
    rows = [
        _row(phase, p, sa, banks, nominal, calibrations)
        for phase in ("prefill", "decode")
        for p in P_COUNTS
        for sa in SA_COUNTS
        for banks in BANK_COUNTS
    ]
    for phase in ("prefill", "decode"):
        phase_rows = [row for row in rows if row["phase"] == phase]
        for p_cores in P_COUNTS:
            reference = _map(phase_rows, phase, p_cores, 1, 1)
            for row in (row for row in phase_rows if row["p_cores"] == p_cores):
                assert row["event"]["dram_total_bytes"] == reference["event"]["dram_total_bytes"]
                assert row["event"]["noc_leaf_bytes"] == reference["event"]["noc_leaf_bytes"]
                assert row["event"]["operation_count"] == reference["event"]["operation_count"]

    comparisons = []
    for phase in ("prefill", "decode"):
        for p in P_COUNTS:
            for banks in BANK_COUNTS:
                sa1 = _map(rows, phase, p, 1, banks)
                sa2 = _map(rows, phase, p, 2, banks)
                comparisons.append({
                    "phase": phase,
                    "p_cores": p,
                    "comparison": f"sa2_over_sa1_wb{banks}",
                    "cycle_speedup": sa1["cycles"] / sa2["cycles"],
                    "energy_change_percent": 100 * (sa2["energy_j"] / sa1["energy_j"] - 1),
                    "edp_change_percent": 100 * (sa2["edp_j_s"] / sa1["edp_j_s"] - 1),
                    "area_change_percent": 100 * (sa2["p_area_mm2"] / sa1["p_area_mm2"] - 1),
                })
            for sa in SA_COUNTS:
                one = _map(rows, phase, p, sa, 1)
                two = _map(rows, phase, p, sa, 2)
                comparisons.append({
                    "phase": phase,
                    "p_cores": p,
                    "comparison": f"wb2_over_wb1_sa{sa}",
                    "cycle_speedup": one["cycles"] / two["cycles"],
                    "energy_change_percent": 100 * (two["energy_j"] / one["energy_j"] - 1),
                    "edp_change_percent": 100 * (two["edp_j_s"] / one["edp_j_s"] - 1),
                    "area_change_percent": 100 * (two["p_area_mm2"] / one["p_area_mm2"] - 1),
                })

    document = {
        "schema": "tvsim.qwen35_weight_bank_dse.v1",
        "scope": {
            "events": "24 operation-level global event replays: Prefill and one h=1024 Decode step",
            "matrix": "P1/P4/P8 x SA1/SA2 x one/two weight banks",
            "mapping": "FFN weight bank 64 -> 64/67 in Prefill; Decode shared weight bank 48 -> 48/67",
            "physical": "second bank adds one 64-KiB/1024-bit/1RW macro per P core; no free NoC/DMA/DRAM scaling",
            "boundary": "mechanism-level DSE only; no complete-Lout, multi-request QoS, P&R or silicon claim",
        },
        "baseline": {"p_sram_banks_per_core": BASELINE_BANKS, "decode_history": HISTORY},
        "results": rows,
        "comparisons": comparisons,
        "summary": {
            phase: {
                str(p): {
                    "sa2_speedup_wb1": _map(rows, phase, p, 1, 1)["cycles"] / _map(rows, phase, p, 2, 1)["cycles"],
                    "sa2_speedup_wb2": _map(rows, phase, p, 1, 2)["cycles"] / _map(rows, phase, p, 2, 2)["cycles"],
                    "wb2_speedup_sa1": _map(rows, phase, p, 1, 1)["cycles"] / _map(rows, phase, p, 1, 2)["cycles"],
                    "wb2_speedup_sa2": _map(rows, phase, p, 2, 1)["cycles"] / _map(rows, phase, p, 2, 2)["cycles"],
                }
                for p in P_COUNTS
            }
            for phase in ("prefill", "decode")
        },
    }
    _write(OUTPUT, document)
    for phase in ("prefill", "decode"):
        for p in P_COUNTS:
            print(phase, f"P{p}", document["summary"][phase][str(p)], flush=True)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
