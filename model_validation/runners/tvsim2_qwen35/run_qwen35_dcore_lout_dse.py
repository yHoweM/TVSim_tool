"""P54: full-Lout D-core-count DSE for D1/D2/D4/D8 on the same 8P system.

D1/D2 use new real event anchors; D4/D8 and P-only reuse P49.  Every row uses
one accounting rule: Prefill/Decode dynamic energy plus always-on P/D static
leakage over the complete request timeline.  P-side hardware is not swept.
"""
from __future__ import annotations

import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    P8_IDLE_SRAM_BANKS,
    load_physical_calibrations,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import (
    BATCH,
    LIN,
    LOUTS,
    P39,
    VALIDATION_HISTORIES,
    anchor_histories,
    interpolate,
    run_anchor,
)
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P49 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_lout_dse/qwen35_dcore_lout_dse_v1.json"
ANCHOR_DIR = OUTPUT.parent / "anchors"
HARDWARE = ("d1", "d2", "d4", "d8")
NEW_HARDWARE = ("d1", "d2")


def _map(anchors: dict, mode: str, field: str) -> dict[int, float]:
    return {int(history): row[field] for history, row in anchors[mode].items()}


def main() -> None:
    sequence = json.loads(P49.read_text(encoding="utf-8"))
    anchors = {
        mode: {int(history): row for history, row in rows.items()}
        for mode, rows in sequence["anchors"].items()
    }
    calibrations = load_physical_calibrations(ROOT)
    nominal = sensitivity_configs()["nominal"]
    histories = anchor_histories()
    validation = []
    for mode in NEW_HARDWARE:
        anchors[mode] = {
            history: run_anchor(mode, history, calibrations, nominal, ANCHOR_DIR)
            for history in histories
        }
        cycle_map = _map(anchors, mode, "cycles")
        energy_map = _map(anchors, mode, "active_energy_j")
        for history in VALIDATION_HISTORIES:
            actual = run_anchor(mode, history, calibrations, nominal, ANCHOR_DIR)
            predicted_cycles = interpolate(cycle_map, history)
            predicted_energy = interpolate(energy_map, history)
            validation.append({
                "mode": mode,
                "history_tokens": history,
                "actual_cycles": actual["cycles"],
                "predicted_cycles": predicted_cycles,
                "cycle_error_percent": 100 * (predicted_cycles / actual["cycles"] - 1),
                "actual_active_energy_j": actual["active_energy_j"],
                "predicted_active_energy_j": predicted_energy,
                "energy_error_percent": 100 * (predicted_energy / actual["active_energy_j"] - 1),
            })

    prefill = next(
        row for row in json.loads(P39.read_text(encoding="utf-8"))["results"]
        if row["configuration"] == "8p_full_h_broadcast_64GBps_2group"
    )
    prefill_dynamic = prefill["energy_j"] - prefill["breakdown_j"]["sram_leakage"]
    p_static_w = P8_IDLE_SRAM_BANKS * calibrations.sram_bank_leakage_w
    cycle_maps = {mode: _map(anchors, mode, "cycles") for mode in ("p_only", *HARDWARE)}
    dynamic_maps = {mode: _map(anchors, mode, "dynamic_energy_j") for mode in ("p_only", *HARDWARE)}
    d_static = {}
    for mode in HARDWARE:
        sample = anchors[mode][LIN]
        d_static[mode] = (
            sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
            + sample["sram_organization"]["core_count"]
            * sample["trees_per_core"]
            * calibrations.dtree_leakage_w
        )
    rows = []
    for lout in LOUTS:
        step_histories = range(LIN, LIN + lout - 1)
        for hardware in HARDWARE:
            for decode_mode in ("p_only", "dtree"):
                source_mode = "p_only" if decode_mode == "p_only" else hardware
                decode_cycles = sum(interpolate(cycle_maps[source_mode], history) for history in step_histories)
                decode_dynamic = sum(
                    interpolate(dynamic_maps[source_mode], history) for history in step_histories
                )
                total_cycles = prefill["cycles"] + decode_cycles
                total_time = total_cycles / FREQUENCY_HZ
                static_energy = (p_static_w + d_static[hardware]) * total_time
                energy = prefill_dynamic + decode_dynamic + static_energy
                sample = anchors[hardware][LIN]
                rows.append({
                    "configuration": f"8p_{hardware}_{decode_mode}_b8_lin{LIN}_lout{lout}",
                    "batch": BATCH,
                    "input_tokens": LIN,
                    "output_tokens": lout,
                    "cached_decode_steps": lout - 1,
                    "d_hardware": hardware,
                    "decode_mode": decode_mode,
                    "d_cores": sample["sram_organization"]["core_count"],
                    "trees_per_d_core": sample["trees_per_core"],
                    "d_sram_banks": sample["sram_organization"]["total_banks"],
                    "d_area_mm2": sample["area"]["total_mm2"],
                    "prefill_cycles": prefill["cycles"],
                    "decode_cycles": decode_cycles,
                    "total_cycles": total_cycles,
                    "total_time_s": total_time,
                    "average_tpot_proxy_s": decode_cycles / FREQUENCY_HZ / (lout - 1),
                    "prefill_dynamic_energy_j": prefill_dynamic,
                    "decode_dynamic_energy_j": decode_dynamic,
                    "timeline_static_energy_j": static_energy,
                    "energy_j": energy,
                    "energy_per_batch_j": energy / BATCH,
                    "energy_per_output_token_j": energy / (BATCH * lout),
                    "edp_j_s": energy * total_time,
                    "edp_per_batch_j_s": energy * total_time / BATCH,
                    "integration": "P49-compatible anchored interpolation; full-timeline static leakage",
                })
    by_config = {row["configuration"]: row for row in rows}
    for row in rows:
        if row["decode_mode"] == "p_only":
            continue
        baseline = by_config[f"8p_{row['d_hardware']}_p_only_b8_lin{LIN}_lout{row['output_tokens']}"]
        row["comparison_vs_same_hardware_p_only"] = {
            "cycle_reduction_percent": 100 * (1 - row["total_cycles"] / baseline["total_cycles"]),
            "average_tpot_change_percent": 100 * (
                row["average_tpot_proxy_s"] / baseline["average_tpot_proxy_s"] - 1
            ),
            "energy_reduction_percent": 100 * (1 - row["energy_j"] / baseline["energy_j"]),
            "edp_reduction_percent": 100 * (1 - row["edp_j_s"] / baseline["edp_j_s"]),
        }

    source_reproduction = []
    source_rows = {row["configuration"]: row for row in sequence["results"]}
    for lout in LOUTS:
        for hardware in ("d4", "d8"):
            for p54_mode, p49_mode in (("p_only", "p_only"), ("dtree", hardware)):
                row = by_config[f"8p_{hardware}_{p54_mode}_b8_lin{LIN}_lout{lout}"]
                source = source_rows[f"8p_{hardware}_{p49_mode}_b8_lin{LIN}_lout{lout}"]
                source_reproduction.append({
                    "p54_configuration": row["configuration"],
                    "p49_configuration": source["configuration"],
                    "cycle_error_percent": 100 * (row["total_cycles"] / source["total_cycles"] - 1),
                    "energy_error_percent": 100 * (row["energy_j"] / source["energy_j"] - 1),
                })
    summary = {"by_lout": {}}
    for lout in LOUTS:
        subset = [row for row in rows if row["output_tokens"] == lout]
        summary["by_lout"][f"Lout{lout}"] = {
            "lowest_energy_configuration": min(subset, key=lambda row: row["energy_j"])["configuration"],
            "lowest_edp_configuration": min(subset, key=lambda row: row["edp_j_s"])["configuration"],
            "lowest_cycles_configuration": min(subset, key=lambda row: row["total_cycles"])["configuration"],
            "lowest_average_tpot_configuration": min(subset, key=lambda row: row["average_tpot_proxy_s"])["configuration"],
        }
    result = {
        "schema": "tvsim.qwen35_dcore_lout_dse.v1",
        "scope": {
            "workload": "B=8, Lin=1024, Lout=256/512/1024; same 8P Prefill for all rows",
            "hardware_sweep": "D1/D2/D4/D8, 16 trees per D core, 64-lane 7-cycle II=1 trees; P core count/SA/SRAM unchanged",
            "new_event_evidence": "D1/D2 each have 17 real anchors and two held-out midpoints; D4/D8 and P-only come from P49",
            "energy": "Prefill/Decode dynamic energy plus always-on P/D SRAM and D-tree static leakage over the complete request cycles",
            "time_unit": "cycles; seconds explicitly at 500 MHz",
        },
        "new_anchor_histories": histories,
        "new_anchors": {mode: anchors[mode] for mode in NEW_HARDWARE},
        "validation": validation,
        "source_reproduction": source_reproduction,
        "results": rows,
        "summary": summary,
        "limitations": [
            "Only D core count is swept; P core count, SA, P-SRAM, trees per D core and DRAM configuration are fixed",
            "D1/D2 full-Lout values use anchored interpolation, not per-token full event replay",
            "D-side area excludes P cores, NoC, DMA, PHY, controller and P&R overhead",
            "This is sequential single-request DSE, not the P50-P53 multi-request service model",
            "Embedding, sampling, EOS, production kernels, full idle power and power gating remain open",
            "All values are model proxies, not silicon measurements or physical signoff",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for lout in LOUTS:
        print(f"Lout={lout}: {json.dumps(summary['by_lout'][f'Lout{lout}'], ensure_ascii=False)}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
