"""P34: replay GDN Yg/state/Out-projection traffic on one SRAM timeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_output_path import (
    MACROBLOCKS,
    OUT_PROJECTION_CYCLES,
    OUT_TILES_PER_MACROBLOCK,
    build_gdn_output_projection_graph,
    fixed_pool_layout,
    fused_yg_gate_cycles,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    BANK_BYTES_PER_CYCLE,
    schedule_bounded_intermediates,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule import (
    build_recurrence_graph,
)
from tvsim_core.targets.qwen35 import (
    GDN_LAYERS,
    Qwen35PrefillConfig,
    audit_prefill_gdn_chunk64_rebaseline,
)

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_output_projection/"
    "qwen35_gdn_output_projection_v1.json"
)


def main() -> None:
    p24 = audit_prefill_gdn_chunk64_rebaseline(
        Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    )
    old_recurrent_cycles = 8 * 32 * 2 * 1716
    old_out_cycles = MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * OUT_PROJECTION_CYCLES
    rows: list[dict[str, Any]] = []
    p33_baselines: dict[tuple[int, str], dict[str, Any]] = {}

    for lanes in (128, 256, 512):
        for mode in ("1rw", "1r1w"):
            baseline = schedule_bounded_intermediates(
                build_recurrence_graph(lanes, row_latency=2),
                2,
                2,
                input_policy="last_use",
                job_scratch_kib=321,
                port_model=mode,
                job_port_model=mode,
                job_bank_count=6,
            )
            baseline_partial = (
                p24["macro_cycles"]["total"]
                - old_recurrent_cycles * GDN_LAYERS
                + baseline["makespan_cycles_per_gdn_layer"] * GDN_LAYERS
            )
            p33_baselines[(lanes, mode)] = {
                "makespan": baseline["makespan_cycles_per_gdn_layer"],
                "partial": baseline_partial,
            }

            for job_bank_count in (6, 5):
                row: dict[str, Any] = {
                    "configuration": f"all_{mode}_{job_bank_count}bank",
                    "fp32_vector_lanes_per_cycle": lanes,
                    "port_model": mode,
                    "job_bank_count_per_job": job_bank_count,
                    "fused_yg_gate_cycles_per_head_chunk": fused_yg_gate_cycles(lanes),
                    "fixed_pool_layout": fixed_pool_layout(job_bank_count),
                    "p33_recurrent_only_cycles": baseline["makespan_cycles_per_gdn_layer"],
                    "p33_partial_path_cycles": baseline_partial,
                }
                try:
                    result = schedule_bounded_intermediates(
                        build_gdn_output_projection_graph(lanes),
                        2,
                        2,
                        input_policy="last_use",
                        job_scratch_kib=321 if job_bank_count == 6 else 289,
                        port_model=mode,
                        job_port_model=mode,
                        job_bank_count=job_bank_count,
                    )
                except RuntimeError as error:
                    if "deadlock" not in str(error):
                        raise
                    row.update(
                        {
                            "status": "infeasible_deadlock",
                            "error": str(error),
                            "sp4_event_replay_feasible": False,
                        }
                    )
                else:
                    makespan = result["makespan_cycles_per_gdn_layer"]
                    partial = (
                        p24["macro_cycles"]["total"]
                        - (old_recurrent_cycles + old_out_cycles) * GDN_LAYERS
                        + makespan * GDN_LAYERS
                    )
                    row.update(
                        result,
                        status="completed",
                        sp4_event_replay_feasible=job_bank_count == 6,
                        output_path_delta_vs_p33_cycles=makespan - baseline["makespan_cycles_per_gdn_layer"],
                        output_path_delta_vs_p33_percent=(
                            100 * (makespan / baseline["makespan_cycles_per_gdn_layer"] - 1)
                        ),
                        p24_replaced_partial_path_cycles=partial,
                        partial_delta_vs_p33_cycles=partial - baseline_partial,
                        partial_delta_vs_p33_percent=100 * (partial / baseline_partial - 1),
                    )
                rows.append(row)

    result = {
        "schema": "tvsim.qwen35_gdn_output_projection.v1",
        "scope": {
            "one_p_core_one_gdn_layer": True,
            "macroblocks_per_layer": MACROBLOCKS,
            "out_tiles_per_macroblock": OUT_TILES_PER_MACROBLOCK,
            "out_projection": "Yg[128,4096] x Wout[4096,128] per N tile; K=4096 continuous",
            "out_projection_sa_cycles_per_tile": OUT_PROJECTION_CYCLES,
            "yg_buffer": "single 512-KiB FP8 macroblock; next-macroblock writes wait for previous last Out projection",
            "out_staging": "two 16-KiB FP8 tiles at offsets 32/48 KiB in the shared QK bank; QK tiles remain at 0/16 KiB",
            "state_pool": "32 independent 64-KiB banks; P32 state traffic retained",
            "yg_traffic": "each output_add writes 8 KiB; each Out tile reads 512 KiB across eight Yg banks",
            "weight_traffic": "each Out tile reads 512 KiB through the 2x16-KiB weight-slice buffers; DRAM refill not timed",
            "x_residual_traffic": "each Out residual reads/writes 16 KiB X and reads 16 KiB staging",
            "bank_bits_per_cycle": BANK_BYTES_PER_CYCLE * 8,
            "scheduler": "P33 oldest-ready FIFO with external Out events; no job admission policy change",
            "old_recurrent_cycles_per_layer": old_recurrent_cycles,
            "old_out_cycles_per_layer": old_out_cycles,
            "p24_partial_baseline_cycles": p24["macro_cycles"]["total"],
            "traffic_per_gdn_layer_kib": {
                "yg_write": MACROBLOCKS * 512,
                "yg_read": MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * 512,
                "out_weight_read": MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * 512,
                "out_staging_write": MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * 16,
                "out_staging_read": MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * 16,
                "x_residual_read": MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * 16,
                "x_residual_write": MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * 16,
            },
        },
        "results": rows,
        "limitations": [
            "Five-bank failure is a deadlock under this FIFO/address allocator, not a proof of a global five-bank lower bound",
            "Six-bank SP=4 closure reserves all 64 banks; job-internal free space is not available for another independent pool",
            "QKV/Z/beta/decay projections still use the P24 serialized background and chunk inputs are ready at t=0",
            "DRAM/NoC weight and activation transfers are not timed; only local SRAM read/write service is included",
            "RMSNorm/SiLU(Z)/gating is a serialized vector/SFU macro proxy, not a validated kernel or numerical result",
            "The traffic contract is operation-level conservative port occupancy, not beat-level SRAM or RTL verification",
            "P24 replacement remains a partial path, not final TTFT; FFN, full Decode, energy and thermal closure remain open",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        if row["status"] != "completed":
            print(
                f"config={row['configuration']:14s} lanes={row['fp32_vector_lanes_per_cycle']:3d} "
                f"INFEASIBLE {row['error']}"
            )
            continue
        print(
            f"config={row['configuration']:14s} lanes={row['fp32_vector_lanes_per_cycle']:3d} "
            f"layer={row['makespan_cycles_per_gdn_layer']:9d} cycles "
            f"partial={row['p24_replaced_partial_path_cycles']:11d} "
            f"deltaP33={row['partial_delta_vs_p33_percent']:+.3f}% "
            f"OutStall={row['vec_out_staging_port_backpressure_cycles']:7d}"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
