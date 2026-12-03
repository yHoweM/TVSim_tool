"""P45: close D-SRAM sharing, D-tree area and compute-leakage accounting."""
from __future__ import annotations

import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import TREE_PIPELINE_CYCLES
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    audited_d_area,
    calibration_metadata,
    dtree_sram_organization,
    evaluate_dtree_physical,
    load_physical_calibrations,
)

ROOT = Path(__file__).resolve().parents[3]
P44 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_partition/qwen35_dtree_partition_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_physical/qwen35_dtree_physical_v1.json"
DTREE = ROOT / "model_validation/evidence/asap7/dtree64/dtree64_results.json"


def main() -> None:
    source = json.loads(P44.read_text(encoding="utf-8"))
    calibrations = load_physical_calibrations(ROOT)
    rows = [evaluate_dtree_physical(case, calibrations) for case in source["results"]]
    by_name = {row["configuration"]: row for row in rows}
    summary = {"configurations": len(rows), "by_batch": {}}
    for batch in sorted({row["batch"] for row in rows}):
        explicit = [row for row in rows if row["batch"] == batch and row["activation_model"] == "explicit"]
        ordered_energy = sorted(explicit, key=lambda row: row["energy_per_batch_j"])
        ordered_active_edp = sorted(explicit, key=lambda row: row["edp_per_batch_j_s"])
        ordered_idle_edp = sorted(
            explicit, key=lambda row: row["edp_per_batch_with_p8_idle_sram_leakage_j_s"]
        )
        ordered_area = sorted(explicit, key=lambda row: row["area"]["total_mm2"])
        summary["by_batch"][f"B{batch}"] = {
            "cycles": {row["configuration"]: row["cycles"] for row in explicit},
            "energy_ranking": [row["configuration"] for row in ordered_energy],
            "active_edp_ranking": [row["configuration"] for row in ordered_active_edp],
            "with_p8_idle_edp_ranking": [row["configuration"] for row in ordered_idle_edp],
            "area_ranking": [row["configuration"] for row in ordered_area],
            "lowest_energy_configuration": ordered_energy[0]["configuration"],
            "best_active_edp_configuration": ordered_active_edp[0]["configuration"],
            "best_with_p8_idle_edp_configuration": ordered_idle_edp[0]["configuration"],
            "smallest_area_configuration": ordered_area[0]["configuration"],
        }
    rtl_pipeline = json.loads(DTREE.read_text(encoding="utf-8"))["verification"]["latency_cycles"]
    result = {
        "schema": "tvsim.qwen35_dtree_physical.v1",
        "source_p44": str(P44.relative_to(ROOT)),
        "scope": {
            "timing": "P44 cycles retained after rebuilding the event graphs with the ASAP7-verified 7-cycle D-tree pipeline",
            "sram": "per-layer private state/KV working sets plus one global 256-KiB striped activation store; no B or D-core replication of full-width activation",
            "energy": "P44 dynamic action energy retained; old per-core 67-bank leakage removed, new total-bank SRAM and D-tree static leakage added",
            "area": "D-side audited area only, including SRAM/tree/vector/SFU/RF; not a complete SoC or P&R area",
            "time_unit": "cycles; seconds explicitly at 500 MHz and single-step proxy only",
        },
        "calibrations": calibration_metadata(calibrations),
        "timing_consistency": {
            "event_pipeline_cycles": TREE_PIPELINE_CYCLES,
            "asap7_rtl_pipeline_cycles": rtl_pipeline,
            "closed": TREE_PIPELINE_CYCLES == rtl_pipeline,
            "status": "P43/P44 event graphs rebuilt with the ASAP7-verified 7-cycle, II=1 D-tree pipeline; P45 reuses those retimed cycles",
        },
        "b8_explicit_organizations": {
            f"D{cores}": dtree_sram_organization(cores, 8) for cores in (1, 2, 4, 8)
        },
        "b8_explicit_areas": {
            f"D{cores}": audited_d_area(cores, 16, 8, calibrations) for cores in (1, 2, 4, 8)
        },
        "results": rows,
        "summary": summary,
        "limitations": [
            "Shared activation banking proves capacity and aggregate striped read bandwidth only; write scheduling and topology remain open",
            "P45 SRAM area/leakage uses a 1RW bank proxy while P44 timing used 1R1W local ports; this physical/timing port mismatch is not closed",
            "Only D-tree static compute leakage is added; vector/SFU/clock idle and dynamic power are not newly calibrated",
            "SRAM and OpenSTA values are calibrated/post-synthesis proxies with ideal wires, not foundry macros, P&R or silicon measurements",
            "P8 idle sensitivity includes fixed 8x67-bank SRAM leakage only, not complete P-core idle power",
            "Only history=1024 first cached Decode is covered; full Lout and mixed Prefill/Decode service remain subsequent work",
        ],
    }
    # Guard against accidentally mixing an incomplete filtered P44 run into P45.
    assert len(rows) == 32 and len(by_name) == 32
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for batch in sorted({row["batch"] for row in rows}):
        for row in rows:
            if row["batch"] == batch and row["activation_model"] == "explicit":
                print(
                    f"{row['configuration']:38s} banks={row['sram_organization']['total_banks']:3d} "
                    f"area={row['area']['total_mm2']:.6f} mm2 E/B={row['energy_per_batch_j']:.6f} J "
                    f"EDP/B={row['edp_per_batch_j_s']:.6f} J.s "
                    f"idleEDP/B={row['edp_per_batch_with_p8_idle_sram_leakage_j_s']:.6f} J.s"
                )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
