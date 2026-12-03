"""Sweep work and scratch bounds for paired c=64 GDN triangular solves."""
from __future__ import annotations

import json
from math import ceil
from pathlib import Path

from tvsim_core.targets.qwen35 import (
    GDN_LAYERS,
    MACROBLOCKS_PER_BATCH,
    P_CORES,
    Qwen35PrefillConfig,
    audit_prefill_gdn_chunk64_rebaseline,
)

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_solver_schedule/"
    "qwen35_gdn_solver_schedule_v1.json"
)


def main() -> None:
    chunk = 64
    dim = 128
    value_heads = 32
    chunks_per_macroblock = 2
    rhs_matrices = 2
    rhs_columns_paired = rhs_matrices * dim
    blocked_dim = 32
    frequency_hz = 500_000_000

    one_rhs_macs = chunk * (chunk - 1) // 2 * dim
    paired_solve_macs = rhs_matrices * one_rhs_macs
    jobs_per_core = (
        GDN_LAYERS
        * MACROBLOCKS_PER_BATCH
        * value_heads
        * chunks_per_macroblock
    )

    # 32x32 blocked forward substitution: two diagonal solves plus one
    # off-diagonal update, with both 128-column RHS matrices packed together.
    diag_block_macs = blocked_dim * (blocked_dim - 1) // 2 * rhs_columns_paired
    offdiag_update_macs = blocked_dim * blocked_dim * rhs_columns_paired
    blocked_total_macs = 2 * diag_block_macs + offdiag_update_macs

    gemm_shapes_mnk = (
        (64, 64, 128),
        (64, 64, 128),
        (64, 128, 128),
        (64, 128, 128),
        (64, 128, 64),
        (128, 128, 64),
    )
    sa_cycles_per_job = sum(k + m + n - 2 for m, n, k in gemm_shapes_mnk)
    sa_demand_cycles_per_core = sa_cycles_per_job * jobs_per_core
    base = audit_prefill_gdn_chunk64_rebaseline(
        Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    )

    cycle_sweep = []
    for fp32_mac_lanes_per_cycle in (128, 256, 512):
        for row_dependency_latency in (0, 2, 4):
            cycles_per_job = sum(
                ceil(rhs_columns_paired * row / fp32_mac_lanes_per_cycle)
                + (row_dependency_latency if row > 0 else 0)
                for row in range(chunk)
            )
            vector_demand = cycles_per_job * jobs_per_core
            scoped_overlap_increment = max(0, vector_demand - sa_demand_cycles_per_core)
            serialized_increment = vector_demand
            cycle_sweep.append(
                {
                    "fp32_mac_lanes_per_cycle": fp32_mac_lanes_per_cycle,
                    "row_dependency_latency_cycles": row_dependency_latency,
                    "paired_solve_cycles_per_head_chunk": cycles_per_job,
                    "vector_solve_demand_cycles_per_p_core": vector_demand,
                    "six_gemm_scoped_overlap_increment_cycles": scoped_overlap_increment,
                    "serialized_increment_cycles": serialized_increment,
                    "six_gemm_scoped_overlap_time_s": base["ttft_macro_s"]
                    + scoped_overlap_increment / frequency_hz,
                    "serialized_ttft_s": base["ttft_macro_s"]
                    + serialized_increment / frequency_hz,
                }
            )

    workspace_ledger = {
        "old_reserved_workspace_kib_per_core": 512,
        "solve_staging_peak_kib": {
            "Q_K_V_fp32_64x128": 3 * 32,
            "Kbeta_and_Vbeta_fp32_64x128": 2 * 32,
            "decay_T_A_fp32_64x64": 3 * 16,
            "decayed_Kbeta_fp32_64x128": 32,
            "two_solve_outputs_U_Kc_fp32_64x128": 2 * 32,
            "subtotal": 304,
            "32x256_fp32_blocked_rhs_staging": 32,
            "beta_decay_and_cumdecay_vectors_rounded": 1,
            "conservative_peak": 337,
        },
        "state_update_peak_kib": {
            "Qd_Kd": 2 * 32,
            "intra_chunk_A": 16,
            "Vnew": 32,
            "chunk_output_and_inter_chunk_accumulator": 2 * 32,
            "temporary_next_state_128x128_fp32": 64,
            "one_matmul_output_tile": 32,
            "rounded_peak": 273,
        },
        "projected_gdn_logical_kib_per_core": 3776 - 512 + 337,
        "other_phase_logical_kib_per_core": {"full_gqa": 3330, "full_h_ffn": 2240},
        "projected_shared_logical_high_water_kib_per_core": max(
            3776 - 512 + 337, 3330, 2240
        ),
        "projected_sp4_headroom_kib_per_core": 4096 - max(
            3776 - 512 + 337, 3330, 2240
        ),
        "64kib_bank_equivalents_for_projected_gdn": ceil((3776 - 512 + 337) / 64),
    }

    result = {
        "schema": "tvsim.qwen35_gdn_solver_schedule.v1",
        "baseline": {
            "p24_tier1_ttft_s": base["ttft_macro_s"],
            "p24_tier1_cycles_per_core": base["macro_cycles"]["total"],
            "frequency_hz": frequency_hz,
            "p_cores": P_CORES,
        },
        "solve_workload": {
            "algorithm": "64x64 unit-lower forward substitution with 128 RHS per solve",
            "rhs_matrices_per_factor": rhs_matrices,
            "paired_rhs_columns": rhs_columns_paired,
            "one_rhs_solve_macs_per_head_chunk": one_rhs_macs,
            "two_rhs_solve_macs_per_head_chunk": paired_solve_macs,
            "32x32_blocked_diagonal_macs_each": diag_block_macs,
            "32x32_blocked_offdiagonal_update_macs": offdiag_update_macs,
            "blocked_mac_total_check": blocked_total_macs,
            "solver_jobs_per_p_core_prefill": jobs_per_core,
            "paired_solve_macs_per_p_core_prefill": paired_solve_macs * jobs_per_core,
            "paired_solve_macs_across_8p_prefill": paired_solve_macs * jobs_per_core * P_CORES,
            "six_main_gemm_sa_cycles_per_head_chunk": sa_cycles_per_job,
            "aggregate_six_gemm_sa_demand_cycles_per_p_core": sa_demand_cycles_per_core,
        },
        "row_serial_vector_sensitivity": {
            "model": "sum_i ceil(256*i / FP32_MAC_lanes) + row_dependency_latency for rows i=1..63",
            "six_gemm_scoped_overlap_assumption": "unlimited buffering across independent heads; solver can overlap only with the six recurrent GEMM SA demand already charged in P24",
            "serialized_assumption": "all six SA GEMMs and paired solve are sequential for each head/chunk",
            "scenarios": cycle_sweep,
        },
        "scratch_capacity_candidate": workspace_ledger,
        "limitations": [
            "FP32 MAC lanes and row-reduction latency are sensitivity parameters, not frozen hardware parameters",
            "perfect cross-head overlap is an optimistic resource-demand lower bound and ignores other GDN vector/SFU work",
            "serialized timing ignores pipeline overlap and is a conservative schedule bound, not a cycle-accurate result",
            "scratch ledger assumes one V head/chunk solve at a time, early release after last use, and a 32 KiB blocked-solver staging tile",
            "bank ports, NoC/DRAM service, double buffering, and physical placement are not included in the projected SRAM candidate",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"paired triangular-solve MACs/core: {paired_solve_macs * jobs_per_core:,}")
    print(f"projected GDN logical SRAM: {workspace_ledger['projected_gdn_logical_kib_per_core']} KiB/core")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
