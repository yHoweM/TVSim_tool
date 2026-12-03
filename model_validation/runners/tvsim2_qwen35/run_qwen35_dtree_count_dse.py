"""P56/P58: full-Lout D4 or D8 trees-per-core DSE for T=4/8/16/32.

T4/T8/T32 use new real event anchors; T16 and P-only reuse P49.  The energy
accounting is identical to P54/P55.  Only the selected D core count's trees
per core is swept.  P56 uses D8 and P58 uses D4.
"""
from __future__ import annotations

import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    P8_IDLE_SRAM_BANKS,
    load_physical_calibrations,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.run_qwen35_dcore_lout_dse import _map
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
P54 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_lout_dse/qwen35_dcore_lout_dse_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_count_dse/qwen35_dtree_count_dse_v1.json"
ANCHOR_DIR = OUTPUT.parent / "anchors"
TREE_COUNTS = (4, 8, 16, 32)
NEW_TREE_COUNTS = (4, 8, 32)


def run_dse(d_mode: str, output: Path, anchor_dir: Path) -> None:
    if d_mode not in {"d4", "d8"}:
        raise ValueError("D-tree count sweep supports d4 or d8")
    sequence = json.loads(P49.read_text(encoding="utf-8"))
    anchors = {16: {int(history): row for history, row in sequence["anchors"][d_mode].items()}}
    calibrations = load_physical_calibrations(ROOT)
    nominal = sensitivity_configs()["nominal"]
    histories = anchor_histories()
    validation = []
    for trees in NEW_TREE_COUNTS:
        anchors[trees] = {
            history: run_anchor(
                d_mode, history, calibrations, nominal, anchor_dir, trees_per_core=trees
            )
            for history in histories
        }
        cycle_map = _map(anchors, trees, "cycles")
        energy_map = _map(anchors, trees, "active_energy_j")
        for history in VALIDATION_HISTORIES:
            actual = run_anchor(
                d_mode, history, calibrations, nominal, anchor_dir, trees_per_core=trees
            )
            predicted_cycles = interpolate(cycle_map, history)
            predicted_energy = interpolate(energy_map, history)
            validation.append({
                "trees_per_core": trees,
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
    cycle_maps = {"p_only": _map(sequence["anchors"], "p_only", "cycles")}
    dynamic_maps = {"p_only": _map(sequence["anchors"], "p_only", "dynamic_energy_j")}
    for trees in TREE_COUNTS:
        cycle_maps[trees] = _map(anchors, trees, "cycles")
        dynamic_maps[trees] = _map(anchors, trees, "dynamic_energy_j")
    d_static = {}
    for trees in TREE_COUNTS:
        sample = anchors[trees][LIN]
        d_static[trees] = (
            sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
            + sample["sram_organization"]["core_count"]
            * sample["trees_per_core"]
            * calibrations.dtree_leakage_w
        )
    rows = []
    for lout in LOUTS:
        histories_in_request = range(LIN, LIN + lout - 1)
        for trees in TREE_COUNTS:
            for decode_mode in ("p_only", "dtree"):
                source_mode = "p_only" if decode_mode == "p_only" else trees
                decode_cycles = sum(
                    interpolate(cycle_maps[source_mode], history) for history in histories_in_request
                )
                decode_dynamic = sum(
                    interpolate(dynamic_maps[source_mode], history) for history in histories_in_request
                )
                total_cycles = prefill["cycles"] + decode_cycles
                total_time = total_cycles / FREQUENCY_HZ
                static_energy = (p_static_w + d_static[trees]) * total_time
                energy = prefill_dynamic + decode_dynamic + static_energy
                sample = anchors[trees][LIN]
                rows.append({
                    "configuration": f"8p_{d_mode}t{trees}_{decode_mode}_b8_lin{LIN}_lout{lout}",
                    "batch": BATCH,
                    "input_tokens": LIN,
                    "output_tokens": lout,
                    "cached_decode_steps": lout - 1,
                    "d_hardware": d_mode,
                    "trees_per_d_core": trees,
                    "total_d_trees": sample["sram_organization"]["core_count"] * trees,
                    "decode_mode": decode_mode,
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
                })
    by_config = {row["configuration"]: row for row in rows}
    for row in rows:
        if row["decode_mode"] == "p_only":
            continue
        baseline = by_config[
            f"8p_{d_mode}t{row['trees_per_d_core']}_p_only_b8_lin{LIN}_lout{row['output_tokens']}"
        ]
        row["comparison_vs_same_hardware_p_only"] = {
            "cycle_reduction_percent": 100 * (1 - row["total_cycles"] / baseline["total_cycles"]),
            "average_tpot_change_percent": 100 * (
                row["average_tpot_proxy_s"] / baseline["average_tpot_proxy_s"] - 1
            ),
            "energy_reduction_percent": 100 * (1 - row["energy_j"] / baseline["energy_j"]),
            "edp_reduction_percent": 100 * (1 - row["edp_j_s"] / baseline["edp_j_s"]),
        }
    source_reproduction = []
    source54 = {row["configuration"]: row for row in json.loads(P54.read_text(encoding="utf-8"))["results"]}
    for lout in LOUTS:
        for decode_mode, source54_mode in (("p_only", "p_only"), ("dtree", "dtree")):
            row = by_config[f"8p_{d_mode}t16_{decode_mode}_b8_lin{LIN}_lout{lout}"]
            source = source54[f"8p_{d_mode}_{source54_mode}_b8_lin{LIN}_lout{lout}"]
            source_reproduction.append({
                "dtree_count_configuration": row["configuration"],
                "p54_configuration": source["configuration"],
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
        "schema": "tvsim.qwen35_dtree_count_dse.v1",
        "scope": {
            "workload": f"B=8, Lin=1024, Lout=256/512/1024; same 8P Prefill and {d_mode.upper()} core count",
            "hardware_sweep": f"{d_mode.upper()} with 4/8/16/32 trees per core; 64-lane 7-cycle II=1 trees",
            "new_event_evidence": "T4/T8/T32 each have 17 real anchors and two held-out midpoints; T16/P-only reuse P49",
            "energy": "same full-timeline dynamic plus always-on static accounting as P54",
            "time_unit": "cycles; seconds explicitly at 500 MHz",
        },
        "new_anchor_histories": histories,
        "new_anchors": {str(trees): anchors[trees] for trees in NEW_TREE_COUNTS},
        "validation": validation,
        "source_reproduction": source_reproduction,
        "results": rows,
        "summary": summary,
        "limitations": [
            f"Only {d_mode.upper()} trees per core is swept; P resources, D core count, SRAM and DRAM are fixed",
            "New full-Lout values use anchored interpolation rather than per-token event replay",
            "D-side area excludes P cores, NoC, DMA, PHY, controller and P&R overhead",
            "This is single-request DSE, not multi-request QoS validation",
            "All values are model proxies, not silicon measurements or physical signoff",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for lout in LOUTS:
        print(f"Lout={lout}: {json.dumps(summary['by_lout'][f'Lout{lout}'], ensure_ascii=False)}")
    print(f"wrote {output}")


def main() -> None:
    run_dse("d8", OUTPUT, ANCHOR_DIR)


if __name__ == "__main__":
    main()
