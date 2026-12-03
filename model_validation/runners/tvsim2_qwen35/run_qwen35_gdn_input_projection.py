"""P35: unified GDN input/Out projections with DRAM/NoC weight refill."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_input_path import (
    BA_PROJECTION_CYCLES,
    INPUT_PROJECTION_CYCLES,
    KEY_GROUPS,
    build_gdn_input_projection_graph,
    input_projection_pool_layout,
    input_projection_traffic_kib,
    old_serialized_gdn_cycles_per_layer,
)
from model_validation.runners.tvsim2_qwen35.gdn_output_path import (
    MACROBLOCKS,
    build_gdn_output_projection_graph,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    BANK_BYTES_PER_CYCLE,
    schedule_bounded_intermediates,
)
from tvsim_core.targets.qwen35 import (
    FREQUENCY_HZ,
    GDN_LAYERS,
    Qwen35PrefillConfig,
    audit_prefill_gdn_chunk64_rebaseline,
)

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_input_projection/"
    "qwen35_gdn_input_projection_v1.json"
)
EXTERNAL_BYTES_PER_CYCLE = {"dram": 128, "noc": 256, "dma": 256}


def replay(
    lanes: int,
    port_model: str,
    group_buffers: int,
    external_bytes_per_cycle: dict[str, int],
) -> dict[str, Any]:
    return schedule_bounded_intermediates(
        build_gdn_input_projection_graph(lanes, group_buffers=group_buffers),
        2,
        2,
        input_policy="last_use",
        job_scratch_kib=321,
        port_model=port_model,
        job_port_model=port_model,
        job_bank_count=6,
        external_bytes_per_cycle=external_bytes_per_cycle,
    )


def main() -> None:
    p24 = audit_prefill_gdn_chunk64_rebaseline(
        Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    )
    replaced = old_serialized_gdn_cycles_per_layer()
    replaced_total = sum(replaced.values())
    rows: list[dict[str, Any]] = []
    p34_baselines: dict[tuple[int, str], dict[str, Any]] = {}

    for lanes in (128, 256, 512):
        for mode in ("1rw", "1r1w"):
            p34 = schedule_bounded_intermediates(
                build_gdn_output_projection_graph(lanes),
                2,
                2,
                input_policy="last_use",
                job_scratch_kib=321,
                port_model=mode,
                job_port_model=mode,
                job_bank_count=6,
            )
            p34_baselines[(lanes, mode)] = p34
            for group_buffers in (1, 2):
                row: dict[str, Any] = {
                    "configuration": f"{mode}_{group_buffers}group_64GBps",
                    "fp32_vector_lanes_per_cycle": lanes,
                    "port_model": mode,
                    "input_group_buffers": group_buffers,
                    "dram_gbps_per_core": 64,
                    "noc_bits_per_cycle": 2048,
                    "dma_bytes_per_cycle": 256,
                    "fixed_pool_layout": input_projection_pool_layout(group_buffers),
                    "p34_unified_cycles": p34["makespan_cycles_per_gdn_layer"],
                }
                try:
                    result = replay(lanes, mode, group_buffers, EXTERNAL_BYTES_PER_CYCLE)
                except RuntimeError as error:
                    if "deadlock" not in str(error):
                        raise
                    row.update(status="infeasible_deadlock", error=str(error))
                else:
                    makespan = result["makespan_cycles_per_gdn_layer"]
                    partial = (
                        p24["macro_cycles"]["total"]
                        - replaced_total * GDN_LAYERS
                        + makespan * GDN_LAYERS
                    )
                    row.update(
                        result,
                        status="completed",
                        p24_replaced_partial_path_cycles=partial,
                        p24_replaced_partial_path_time_s=partial / FREQUENCY_HZ,
                        delta_vs_p34_cycles=makespan - p34["makespan_cycles_per_gdn_layer"],
                        delta_vs_p34_percent=100 * (makespan / p34["makespan_cycles_per_gdn_layer"] - 1),
                    )
                rows.append(row)

    by_config = {
        (
            row["fp32_vector_lanes_per_cycle"],
            row["port_model"],
            row["input_group_buffers"],
        ): row
        for row in rows
    }
    for row in rows:
        if row["status"] != "completed" or row["input_group_buffers"] != 2:
            continue
        single = by_config[(row["fp32_vector_lanes_per_cycle"], row["port_model"], 1)]
        if single["status"] == "completed":
            dual = row["makespan_cycles_per_gdn_layer"]
            one = single["makespan_cycles_per_gdn_layer"]
            row["dual_group_reduction_vs_single_cycles"] = one - dual
            row["dual_group_reduction_vs_single_percent"] = 100 * (1 - dual / one)

    sensitivity: list[dict[str, Any]] = []
    for dram_gbps in (32, 128):
        external = dict(EXTERNAL_BYTES_PER_CYCLE)
        external["dram"] = dram_gbps * 2  # 500 MHz: 2 B/cycle per GB/s
        result = replay(256, "1r1w", 2, external)
        sensitivity.append(
            {
                "configuration": f"1r1w_2group_{dram_gbps}GBps",
                "fp32_vector_lanes_per_cycle": 256,
                "port_model": "1r1w",
                "input_group_buffers": 2,
                "dram_gbps_per_core": dram_gbps,
                "external_bytes_per_cycle": external,
                **result,
            }
        )

    completed = [row for row in rows if row["status"] == "completed"]
    result = {
        "schema": "tvsim.qwen35_gdn_input_projection.v1",
        "scope": {
            "one_p_core_one_gdn_layer": True,
            "macroblocks_per_layer": MACROBLOCKS,
            "key_groups_per_macroblock": KEY_GROUPS,
            "input_projections_per_macroblock": KEY_GROUPS * 6 + 1,
            "qkvz_projection": "X[128,4096] x W[4096,128] per Q/K/V/Z output tile",
            "ba_projection": "one packed X[128,4096] x Wba[4096,64] per macroblock",
            "input_projection_sa_cycles": INPUT_PROJECTION_CYCLES,
            "ba_projection_sa_cycles": BA_PROJECTION_CYCLES,
            "x_load": "one 512-KiB X macroblock per external transfer; next X waits for all previous Out residuals",
            "weight_refill": "every input/Out projection streams its FP8 weights through bank 48 with simultaneous local refill write",
            "group_reuse": "group g+N waits for both V heads in both chunks of group g; N is the one/two group-buffer count",
            "external_resources": "DRAM/NoC/DMA transfers join the SA/DMA operation timeline; each resource is conservatively held for full operation service",
            "bank_bits_per_cycle": BANK_BYTES_PER_CYCLE * 8,
            "external_bytes_per_cycle_baseline": EXTERNAL_BYTES_PER_CYCLE,
            "dram_gbps_per_core_baseline": 64,
            "old_serialized_gdn_cycles_per_layer_replaced": replaced,
            "p24_partial_baseline_cycles": p24["macro_cycles"]["total"],
            "traffic_per_gdn_layer_kib": input_projection_traffic_kib(),
        },
        "results": rows,
        "bandwidth_sensitivity": sensitivity,
        "summary": {
            "completed": len(completed),
            "infeasible": len(rows) - len(completed),
            "single_group_sp4_feasible": input_projection_pool_layout(1)["sp4_physical_feasible"],
            "dual_group_total_banks": input_projection_pool_layout(2)["bank_count"],
            "dual_group_total_capacity_kib": input_projection_pool_layout(2)["total_capacity_kib"],
        },
        "limitations": [
            "This closes linear input/Out projections and conservative external streams, not a validated production GDN kernel",
            "Depthwise convolution, Q/K normalization, beta/decay SFU generation and mixed-precision conversion remain folded into macro proxies or uncalibrated operations",
            "DRAM is a sustainable-bandwidth resource here, not command-level Ramulator timing; NoC routing and DRAM refresh are not modeled",
            "All touched banks and external resources are held for the full macro-operation service; this is conservative and not beat-level timing",
            "Single Yg and two Out staging slots remain unchanged; no whole-bank FIFO headroom is claimed",
            "Two input groups require 66 banks/4224 KiB and are not an SP=4 MiB mapping",
            "P24 replacement is still a partial Prefill path with serialized GQA/FFN background, not final TTFT; Decode, energy and thermal closure remain open",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        if row["status"] != "completed":
            print(f"config={row['configuration']:22s} INFEASIBLE {row['error']}")
            continue
        reduction = row.get("dual_group_reduction_vs_single_percent")
        reduction_text = "" if reduction is None else f" dualGain={reduction:5.2f}%"
        print(
            f"config={row['configuration']:22s} lanes={row['fp32_vector_lanes_per_cycle']:3d} "
            f"layer={row['makespan_cycles_per_gdn_layer']:9d} cycles "
            f"partial={row['p24_replaced_partial_path_cycles']:11d}{reduction_text}"
        )
    for row in sensitivity:
        print(
            f"config={row['configuration']:22s} layer={row['makespan_cycles_per_gdn_layer']:9d} "
            f"DRAMstall={row['external_resource_stall_cycles']['dram']}"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
