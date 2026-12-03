"""P48: phase-composed 8P Prefill -> first cached Decode with P/D idle leakage."""
from __future__ import annotations

import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P39 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/qwen35_prefill_energy_v1.json"
P42 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_decode_energy/qwen35_decode_energy_v1.json"
P47 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_shared_activation/qwen35_shared_activation_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_decode/qwen35_prefill_decode_v1.json"
PREFILL_CONFIG = "8p_full_h_broadcast_64GBps_2group"
P_ONLY_CONFIG = "8p_broadcast_64GBps"
BATCH = 8


def main() -> None:
    prefill = next(
        row for row in json.loads(P39.read_text(encoding="utf-8"))["results"]
        if row["configuration"] == PREFILL_CONFIG
    )
    p_only = next(
        row for row in json.loads(P42.read_text(encoding="utf-8"))["results"]
        if row["configuration"] == P_ONLY_CONFIG
    )
    d47 = {
        row["core_count"]: row for row in json.loads(P47.read_text(encoding="utf-8"))["results"]
        if row["batch"] == BATCH and row["activation_model"] == "explicit"
    }
    cal = load_physical_calibrations(ROOT)
    rows = []
    for cores in (4, 8):
        d = d47[cores]
        trees = d["trees_per_core"]
        d_idle_power = (
            d["sram_organization"]["total_banks"] * cal.sram_bank_leakage_w
            + cores * trees * cal.dtree_leakage_w
        )
        for mode in ("p_only", "dtree"):
            decode_cycles = p_only["cycles"] if mode == "p_only" else d["cycles"]
            prefill_cycles = prefill["cycles"]
            total_cycles = prefill_cycles + decode_cycles
            prefill_time = prefill_cycles / FREQUENCY_HZ
            decode_time = decode_cycles / FREQUENCY_HZ
            total_time = total_cycles / FREQUENCY_HZ
            d_idle_prefill = d_idle_power * prefill_time
            if mode == "p_only":
                decode_active = p_only["energy_j"]
                d_idle_decode = d_idle_power * decode_time
            else:
                # P47 D active energy plus the explicit 8P idle-SRAM sensitivity.
                decode_active = d["energy_with_p8_idle_sram_leakage_j"]
                d_idle_decode = 0.0
            energy = prefill["energy_j"] + d_idle_prefill + decode_active + d_idle_decode
            rows.append({
                "configuration": f"8p_d{cores}_{mode}_b8_lin1024_first_decode",
                "batch": BATCH,
                "input_tokens": 1024,
                "history_tokens_at_decode": 1024,
                "decode_steps": 1,
                "d_cores": cores,
                "trees_per_d_core": trees,
                "decode_mode": mode,
                "timeline_cycles": {
                    "prefill_start": 0,
                    "prefill_end": prefill_cycles,
                    "decode_start": prefill_cycles,
                    "decode_end": total_cycles,
                    "total": total_cycles,
                },
                "prefill_cycles": prefill_cycles,
                "first_cached_decode_cycles": decode_cycles,
                "total_cycles": total_cycles,
                "ttft_proxy_s": prefill_time,
                "first_cached_decode_time_s": decode_time,
                "time_to_second_token_s": total_time,
                "d_idle_sram_and_tree_power_w": d_idle_power,
                "energy_breakdown_j": {
                    "prefill_p_active": prefill["energy_j"],
                    "prefill_d_idle_sram_and_tree": d_idle_prefill,
                    "decode_active_with_p8_idle_sram" if mode == "dtree" else "decode_p_active": decode_active,
                    "decode_d_idle_sram_and_tree": d_idle_decode,
                },
                "energy_j": energy,
                "energy_per_batch_j": energy / BATCH,
                "edp_j_s": energy * total_time,
                "edp_per_batch_j_s": energy * total_time / BATCH,
                "d_area_mm2": d["area"]["total_mm2"],
                "sources": {
                    "prefill": PREFILL_CONFIG,
                    "decode": P_ONLY_CONFIG if mode == "p_only" else d["configuration"],
                },
                "scope": "phase-composed audited event results, not a merged operation-level multi-request scheduler",
            })
    by_config = {row["configuration"]: row for row in rows}
    for cores in (4, 8):
        candidate = by_config[f"8p_d{cores}_dtree_b8_lin1024_first_decode"]
        baseline = by_config[f"8p_d{cores}_p_only_b8_lin1024_first_decode"]
        candidate["comparison_vs_same_hardware_p_only"] = {
            "configuration": baseline["configuration"],
            "cycle_reduction_percent": 100 * (1 - candidate["total_cycles"] / baseline["total_cycles"]),
            "decode_cycle_change_percent": 100 * (candidate["first_cached_decode_cycles"] / baseline["first_cached_decode_cycles"] - 1),
            "energy_reduction_percent": 100 * (1 - candidate["energy_j"] / baseline["energy_j"]),
            "edp_reduction_percent": 100 * (1 - candidate["edp_j_s"] / baseline["edp_j_s"]),
            "energy_per_batch_reduction_percent": 100 * (1 - candidate["energy_per_batch_j"] / baseline["energy_per_batch_j"]),
            "edp_per_batch_reduction_percent": 100 * (1 - candidate["edp_per_batch_j_s"] / baseline["edp_per_batch_j_s"]),
        }
    result = {
        "schema": "tvsim.qwen35_prefill_decode.v1",
        "scope": {
            "workload": "B=8, Lin=1024, one cached Decode step at history=1024; no full-Lout integration",
            "timeline": "sequential Prefill then first Decode; phase boundaries are continuous and no overlap is assumed within one request",
            "prefill": "8P full-H, dual input groups, broadcast, 64 GB/s, P39 energy",
            "decode": "P47 explicit shared-activation D4/D8, 1RW, 7-cycle II=1 D-tree, or same-hardware P-only P42 baseline",
            "idle": "D SRAM+D-tree static leakage during Prefill and P-only Decode; 8P SRAM leakage during D-tree Decode",
            "time_unit": "cycles; seconds explicitly at 500 MHz",
        },
        "results": rows,
        "summary": {
            "configurations": len(rows),
            "lowest_energy_configuration": min(rows, key=lambda row: row["energy_j"])["configuration"],
            "lowest_edp_configuration": min(rows, key=lambda row: row["edp_j_s"])["configuration"],
            "lowest_cycles_configuration": min(rows, key=lambda row: row["total_cycles"])["configuration"],
        },
        "limitations": [
            "This is a phase-composed single-request timeline, not a merged operation-level or multi-request mixed-service event graph",
            "Only the first cached Decode step is included; full Lout, average TPOT, throughput and tail latency are not reported",
            "Idle power includes SRAM and D-tree static leakage only; SA/vector/SFU/clock/NoC idle power and power gating remain open",
            "P-only and D-tree energies inherit their respective P42/P47 coefficients and are not silicon measurements",
            "Prefill remains 1R1W P38/P39 timing while the D-side local banks are 1RW; these are different physical core types",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(
            f"{row['configuration']:42s} cycles={row['total_cycles']:11d} "
            f"E={row['energy_j']:.6f} J EDP={row['edp_j_s']:.6f} J.s"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
