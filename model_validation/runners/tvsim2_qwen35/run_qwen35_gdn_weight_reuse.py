"""P36: cross-macroblock weight residency and ideal 8P broadcast DSE."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_input_path import (
    build_gdn_input_projection_graph,
)
from model_validation.runners.tvsim2_qwen35.gdn_weight_reuse import (
    CACHE_TILE_KIB,
    apply_static_weight_residency,
    broadcast_traffic_kib,
    cache_physical_layout,
    external_traffic_kib,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    schedule_bounded_intermediates,
)
from tvsim_core.targets.qwen35 import FREQUENCY_HZ, Qwen35PrefillConfig

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_weight_reuse/"
    "qwen35_gdn_weight_reuse_v1.json"
)
LANES = 256
CACHE_TILES = (0, 1, 2, 4, 8, 16, 32)


def replay(
    base: list[dict[str, Any]],
    port_model: str,
    group_buffers: int,
    cache_tiles: int,
    priority: str,
    dram_bytes_per_cycle: int = 128,
) -> tuple[dict[str, Any], dict[str, int]]:
    bank_start = 64 if group_buffers == 1 else 66
    ops = apply_static_weight_residency(
        base,
        cache_tiles,
        priority,
        bank_start=bank_start,
    )
    result = schedule_bounded_intermediates(
        ops,
        2,
        2,
        input_policy="last_use",
        job_scratch_kib=321,
        port_model=port_model,
        job_port_model=port_model,
        job_bank_count=6,
        external_bytes_per_cycle={
            "dram": dram_bytes_per_cycle,
            "noc": 256,
            "dma": 256,
        },
    )
    return result, external_traffic_kib(ops)


def energy_sensitivity(
    result: dict[str, Any],
    traffic: dict[str, int],
    cache_tiles: int,
    config: Qwen35PrefillConfig,
) -> dict[str, float]:
    dram_energy_j = traffic["total"] * 1024 * config.dram_pj_per_byte * 1e-12
    cache_banks = cache_tiles * 8
    cache_leakage_j = (
        cache_banks
        * config.sram_leakage_mw_per_64kib_bank
        * 1e-3
        * result["makespan_cycles_per_gdn_layer"]
        / FREQUENCY_HZ
    )
    return {
        "dram_read_energy_j": dram_energy_j,
        "added_cache_leakage_j": cache_leakage_j,
        "dram_plus_added_cache_leakage_j": dram_energy_j + cache_leakage_j,
    }


def main() -> None:
    energy_config = Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    bases = {
        group_buffers: build_gdn_input_projection_graph(
            LANES,
            group_buffers=group_buffers,
        )
        for group_buffers in (1, 2)
    }
    rows: list[dict[str, Any]] = []
    references: dict[tuple[int, str], dict[str, Any]] = {}

    for group_buffers in (1, 2):
        for port_model in ("1r1w", "1rw"):
            for cache_tiles in CACHE_TILES:
                priorities = ("input_first",) if cache_tiles == 0 else ("input_first", "out_first")
                for priority in priorities:
                    result, traffic = replay(
                        bases[group_buffers],
                        port_model,
                        group_buffers,
                        cache_tiles,
                        priority,
                    )
                    row = {
                        "configuration": f"{port_model}_{group_buffers}group_{priority}_c{cache_tiles}",
                        "fp32_vector_lanes_per_cycle": LANES,
                        "port_model": port_model,
                        "input_group_buffers": group_buffers,
                        "priority": priority,
                        "cache_tiles": cache_tiles,
                        "cache_capacity_kib": cache_tiles * CACHE_TILE_KIB,
                        "dram_gbps_per_core": 64,
                        **result,
                        "physical_layout": cache_physical_layout(group_buffers, cache_tiles),
                        "external_traffic_kib": traffic,
                        "broadcast_traffic_kib": broadcast_traffic_kib(traffic),
                        **energy_sensitivity(result, traffic, cache_tiles, energy_config),
                    }
                    if cache_tiles == 0:
                        references[(group_buffers, port_model)] = row
                    rows.append(row)

    for row in rows:
        reference = references[(row["input_group_buffers"], row["port_model"])]
        row["dram_bytes_saved_vs_no_cache"] = 1024 * (
            reference["external_traffic_kib"]["total"]
            - row["external_traffic_kib"]["total"]
        )
        row["dram_energy_saved_vs_no_cache_j"] = (
            reference["dram_read_energy_j"] - row["dram_read_energy_j"]
        )
        row["net_partial_savings_vs_no_cache_j"] = (
            row["dram_energy_saved_vs_no_cache_j"]
            - row["added_cache_leakage_j"]
        )
        row["makespan_saved_vs_no_cache_cycles"] = (
            reference["makespan_cycles_per_gdn_layer"]
            - row["makespan_cycles_per_gdn_layer"]
        )
        row["makespan_reduction_vs_no_cache_percent"] = 100 * (
            1
            - row["makespan_cycles_per_gdn_layer"]
            / reference["makespan_cycles_per_gdn_layer"]
        )
        broadcast = row["broadcast_traffic_kib"]
        row["unicast_8p_dram_read_energy_j"] = (
            broadcast["unicast_dram"] * 1024 * energy_config.dram_pj_per_byte * 1e-12
        )
        row["ideal_broadcast_8p_dram_read_energy_j"] = (
            broadcast["broadcast_dram"] * 1024 * energy_config.dram_pj_per_byte * 1e-12
        )
        row["unicast_8p_dram_plus_cache_leakage_j"] = (
            row["unicast_8p_dram_read_energy_j"] + 8 * row["added_cache_leakage_j"]
        )
        row["ideal_broadcast_8p_dram_plus_cache_leakage_j"] = (
            row["ideal_broadcast_8p_dram_read_energy_j"] + 8 * row["added_cache_leakage_j"]
        )

    # Same 64-GB/s aggregate DRAM budget for eight P cores.  Unicast gives each
    # core 8 GB/s=16 B/cycle.  Ideal synchronized broadcast reads each weight
    # once at 64 GB/s=128 B/cycle, while every NoC leaf still receives its copy.
    bandwidth_rows: list[dict[str, Any]] = []
    for cache_tiles in (0, 4, 16, 32):
        priorities = ("input_first",) if cache_tiles == 0 else ("input_first", "out_first")
        for priority in priorities:
            for delivery, dram_bpc in (("unicast", 16), ("ideal_broadcast", 128)):
                result, traffic = replay(
                    bases[1],
                    "1r1w",
                    1,
                    cache_tiles,
                    priority,
                    dram_bytes_per_cycle=dram_bpc,
                )
                bandwidth_rows.append(
                    {
                        "configuration": f"{delivery}_{priority}_c{cache_tiles}_64GBpsAggregate",
                        "delivery": delivery,
                        "aggregate_dram_gbps_8p": 64,
                        "effective_per_core_dram_gbps": 8 if delivery == "unicast" else 64,
                        "dram_bytes_per_cycle_for_service": dram_bpc,
                        "priority": priority,
                        "cache_tiles": cache_tiles,
                        "cache_capacity_kib": cache_tiles * CACHE_TILE_KIB,
                        **result,
                        "external_traffic_per_core_kib": traffic,
                        "broadcast_traffic_kib": broadcast_traffic_kib(traffic),
                    }
                )

    result = {
        "schema": "tvsim.qwen35_gdn_weight_reuse.v1",
        "scope": {
            "one_p_core_one_gdn_layer_for_event_cycles": True,
            "fp32_vector_lanes_per_cycle": LANES,
            "cache_candidates": "128 unique 512-KiB tiles: 96 Q/K/V/Z and 32 Out; packed b/a is always streamed",
            "cache_policy": "static within one layer; macroblock 0 cold miss, macroblocks 1--7 warm hits",
            "cache_priority": "input_first or out_first; each cached tile has eight dedicated 64-KiB banks",
            "cache_tile_sweep": list(CACHE_TILES),
            "baseline_dram_gbps_per_core": 64,
            "energy_coefficients": {
                "dram_pj_per_byte": energy_config.dram_pj_per_byte,
                "added_sram_leakage_mw_per_64kib_bank": energy_config.sram_leakage_mw_per_64kib_bank,
            },
            "energy_scope": "DRAM read energy plus added cache-bank leakage only; excludes NoC, SRAM dynamic, compute and base leakage changes",
            "broadcast": "eight synchronized P cores share weight DRAM reads; X remains private and NoC leaf delivery remains eight copies",
            "bandwidth_fair_case": "64 GB/s aggregate for 8P: unicast 8 GB/s/core versus ideal broadcast 64 GB/s shared weight stream",
        },
        "results": rows,
        "aggregate_bandwidth_results": bandwidth_rows,
        "summary": {
            "event_replays": len(rows) + len(bandwidth_rows),
            "no_cache_unicast_8p_dram_kib": rows[0]["broadcast_traffic_kib"]["unicast_dram"],
            "no_cache_broadcast_8p_dram_kib": rows[0]["broadcast_traffic_kib"]["broadcast_dram"],
            "no_cache_broadcast_noc_leaf_kib": rows[0]["broadcast_traffic_kib"]["broadcast_noc_leaf"],
            "no_cache_unicast_8p_dram_read_energy_j": rows[0]["unicast_8p_dram_read_energy_j"],
            "no_cache_broadcast_8p_dram_read_energy_j": rows[0]["ideal_broadcast_8p_dram_read_energy_j"],
            "positive_cache_energy_points": sum(
                row["cache_tiles"] > 0 and row["net_partial_savings_vs_no_cache_j"] > 0
                for row in rows
            ),
            "max_net_partial_savings_j": max(row["net_partial_savings_vs_no_cache_j"] for row in rows),
        },
        "limitations": [
            "Static cache selection is not a replacement-aware cache controller; cross-layer residency is excluded",
            "The packed b/a weight is not cached in this sweep",
            "Broadcast cycles are an ideal synchronized per-core-equivalent scenario, not a global 8P NoC/DRAM arbitration simulation",
            "NoC multicast fanout, routing, link contention and FIFO capacity remain unmodeled; NoC leaf bytes are not reduced eightfold",
            "Energy is a sensitivity account using nominal coefficients, not complete chip energy or calibrated 3D DRAM energy",
            "Added cache leakage is included, but SRAM dynamic energy and base leakage changes are excluded",
            "Single GDN layer results are not final TTFT, TPOT, area, thermal or P/D configuration conclusions",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")

    for row in rows:
        if row["cache_tiles"] not in (0, 4, 16, 32):
            continue
        print(
            f"{row['configuration']:34s} layer={row['makespan_cycles_per_gdn_layer']:9d} "
            f"traffic={row['external_traffic_kib']['total']:6d} KiB "
            f"saved={row['makespan_reduction_vs_no_cache_percent']:5.2f}% "
            f"netE={row['net_partial_savings_vs_no_cache_j']:.6f} J"
        )
    print("aggregate 64 GB/s across 8P:")
    for row in bandwidth_rows:
        if row["priority"] == "out_first" or row["cache_tiles"] == 0:
            print(
                f"{row['configuration']:44s} layer={row['makespan_cycles_per_gdn_layer']:9d} "
                f"DRAM8P={row['broadcast_traffic_kib']['unicast_dram'] if row['delivery'] == 'unicast' else row['broadcast_traffic_kib']['broadcast_dram']:7d} KiB"
            )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
