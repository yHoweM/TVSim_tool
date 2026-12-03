"""Run the P20 SP=4/5/6 MiB prefill audit and an SP=8 full-X point."""
from __future__ import annotations

import json
from pathlib import Path

from tvsim_core.targets.qwen35 import Qwen35PrefillConfig, audit_prefill

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_sram_dse/"
    "qwen35_prefill_sram_dse.json"
)


def main() -> None:
    points = [audit_prefill(Qwen35PrefillConfig(sp_mib=sp)) for sp in (4, 5, 6, 8)]
    baseline = points[0]
    comparisons = []
    for point in points:
        dram_delta = (
            baseline["dram_bytes"]["total"] - point["dram_bytes"]["total"]
        )
        comparisons.append(
            {
                "sp_mib": point["config"]["sp_mib_per_p_core"],
                "dram_bytes_saved_vs_sp4": dram_delta,
                "dram_energy_saved_j_vs_sp4": (
                    baseline["energy_j"]["dram_estimated"]
                    - point["energy_j"]["dram_estimated"]
                ),
                "leakage_energy_delta_j_vs_sp4": (
                    point["energy_j"]["p_sram_leakage_sensitivity"]
                    - baseline["energy_j"]["p_sram_leakage_sensitivity"]
                ),
                "partial_energy_delta_j_vs_sp4": (
                    point["energy_j"]["partial_total"]
                    - baseline["energy_j"]["partial_total"]
                ),
                "leakage_energy_macro_delta_j_vs_sp4": (
                    point["energy_j"]["p_sram_leakage_macro_sensitivity"]
                    - baseline["energy_j"]["p_sram_leakage_macro_sensitivity"]
                ),
                "partial_energy_macro_delta_j_vs_sp4": (
                    point["energy_j"]["partial_total_macro"]
                    - baseline["energy_j"]["partial_total_macro"]
                ),
            }
        )
    ffn_capacity_ablation = {
        mode: {
            "sram": audit_prefill(Qwen35PrefillConfig(sp_mib=4, ffn_mode=mode))["sram"],
            "ttft_macro_s": audit_prefill(
                Qwen35PrefillConfig(sp_mib=4, ffn_mode=mode)
            )["ttft_macro_s"],
        }
        for mode in ("stream_downacc", "full_h")
    }
    result = {
        "schema": "tvsim.qwen35_prefill_sram_dse.v2",
        "points": points,
        "comparisons_vs_sp4": comparisons,
        "ffn_capacity_ablation": ffn_capacity_ablation,
        "limitations": [
            "Tier-1 SA fill/drain is a K+M+N-2 wavefront proxy",
            "Online softmax and FFN SiLU are serialized with SA; GDN vector/SFU is not timed",
            "GDN triangular solves, DRAM efficiency and NoC/SRAM backpressure are not timed",
            "Partial energy excludes SRAM/NoC dynamic and vector/SFU energy",
            "Checkpoint reuse is a deterministic capacity policy, not a learned scheduler result",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("SP(MiB)  retained_X  DRAM(GiB)  ideal(s)  macro(s)  macro_E(J)  delta_E_vs4(J)")
    for point, comparison in zip(points, comparisons):
        print(
            f"{point['config']['sp_mib_per_p_core']:7.1f}  "
            f"{point['sram']['retained_next_layer_x_macroblocks_per_core']:10d}  "
            f"{point['dram_bytes']['total'] / 2**30:10.3f}  "
            f"{point['ttft_ideal_s']:8.6f}  "
            f"{point['ttft_macro_s']:8.6f}  "
            f"{point['energy_j']['partial_total_macro']:10.3f}  "
            f"{comparison['partial_energy_macro_delta_j_vs_sp4']:15.3f}"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
