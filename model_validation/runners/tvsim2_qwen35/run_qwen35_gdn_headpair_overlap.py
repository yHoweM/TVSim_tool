"""Quantify paired-V-head QK reuse and its scratch/bank tradeoff."""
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
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_headpair_overlap/"
    "qwen35_gdn_headpair_overlap_v1.json"
)


def main() -> None:
    c = 64
    d = 128
    value_heads = 32
    key_heads = 16
    chunks_per_macroblock = 2
    qk_macs_per_gemm = c * c * d
    qk_sa_cycles = d + c + c - 2
    pre_per_vhead_cycles = qk_sa_cycles  # K_beta @ K.T
    post_per_vhead_cycles = (d + c + d - 2) * 2 + (c + c + d - 2) + (c + d + d - 2)
    shared_qk_cycles_per_keyhead_chunk = qk_sa_cycles

    pair_chunk_jobs_per_macroblock = key_heads * chunks_per_macroblock
    unshared_sa_cycles_per_macroblock = 32 * chunks_per_macroblock * (
        pre_per_vhead_cycles + qk_sa_cycles + post_per_vhead_cycles
    )
    paired_sa_cycles_per_macroblock = pair_chunk_jobs_per_macroblock * (
        2 * pre_per_vhead_cycles
        + shared_qk_cycles_per_keyhead_chunk
        + 2 * post_per_vhead_cycles
    )
    qk_macs_saved_per_macroblock_per_core = (
        value_heads - key_heads
    ) * chunks_per_macroblock * qk_macs_per_gemm
    qk_cycles_saved_per_macroblock_per_core = (
        value_heads - key_heads
    ) * chunks_per_macroblock * qk_sa_cycles
    qk_decay_elements_per_macroblock_per_core = (
        value_heads * chunks_per_macroblock * c * c
    )

    base = audit_prefill_gdn_chunk64_rebaseline(
        Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    )
    gdn_macroblocks_prefill_per_core = GDN_LAYERS * MACROBLOCKS_PER_BATCH
    jobs_per_macroblock_per_core = value_heads * chunks_per_macroblock

    scenarios = []
    for fp32_mac_lanes_per_cycle in (128, 256, 512):
        for row_dependency_latency in (0, 2, 4):
            solve_cycles_per_head_chunk = sum(
                ceil((2 * d) * row / fp32_mac_lanes_per_cycle)
                + (row_dependency_latency if row > 0 else 0)
                for row in range(c)
            )
            solve_cycles_per_macroblock = (
                solve_cycles_per_head_chunk * jobs_per_macroblock_per_core
            )
            hadamard_cycles_per_macroblock = ceil(
                qk_decay_elements_per_macroblock_per_core
                / fp32_mac_lanes_per_cycle
            )
            vector_cycles_per_macroblock = (
                solve_cycles_per_macroblock + hadamard_cycles_per_macroblock
            )
            scoped_overlap_cycles = max(
                paired_sa_cycles_per_macroblock,
                vector_cycles_per_macroblock,
            )
            serial_cycles = paired_sa_cycles_per_macroblock + vector_cycles_per_macroblock
            base_old_sa_cycles = unshared_sa_cycles_per_macroblock
            delta_scoped = (
                scoped_overlap_cycles - base_old_sa_cycles
            ) * gdn_macroblocks_prefill_per_core
            delta_serial = (serial_cycles - base_old_sa_cycles) * gdn_macroblocks_prefill_per_core
            scenarios.append(
                {
                    "fp32_mac_lanes_per_cycle": fp32_mac_lanes_per_cycle,
                    "row_dependency_latency_cycles": row_dependency_latency,
                    "solver_cycles_per_head_chunk": solve_cycles_per_head_chunk,
                    "hadamard_cycles_per_128_token_macroblock": hadamard_cycles_per_macroblock,
                    "paired_sa_cycles_per_128_token_macroblock": paired_sa_cycles_per_macroblock,
                    "vector_cycles_per_128_token_macroblock": vector_cycles_per_macroblock,
                    "six_gemm_scope_increment_cycles_per_prefill": delta_scoped,
                    "six_gemm_scope_time_s": base["ttft_macro_s"] + delta_scoped / 500_000_000,
                    "serialized_increment_cycles_per_prefill": delta_serial,
                    "serialized_partial_time_s": base["ttft_macro_s"] + delta_serial / 500_000_000,
                }
            )

    other_pools = {
        "X": {"kib": 512, "64kib_banks": 8},
        "FP32_state_pool": {"kib": 2048, "64kib_banks": 32},
        "Yg": {"kib": 512, "64kib_banks": 8},
        "QKV": {"kib": 64, "64kib_banks": 1},
        "Z": {"kib": 32, "64kib_banks": 1},
        "weights": {"kib": 32, "64kib_banks_capacity_pack": 1, "64kib_banks_conflict_free_pingpong": 2},
        "b_a": {"kib": 8, "64kib_banks": 1},
        "conv_weights_history": {"kib": 56, "64kib_banks": 1},
    }
    fixed_non_scratch_banks_capacity_pack = 48 + 1 + 1 + 1 + 1 + 1
    fixed_non_scratch_banks_conflict_free = 48 + 1 + 1 + 2 + 1 + 1

    result = {
        "schema": "tvsim.qwen35_gdn_headpair_overlap.v1",
        "algorithm_reference": {
            "transformers_commit": "42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55",
            "key_heads": key_heads,
            "value_heads": value_heads,
            "head_dim": d,
            "observation": "Q/K repeat across two value heads; raw QK^T can be computed once, then each value head applies its own pairwise decay",
        },
        "per_macroblock_sa_work": {
            "unshared_reference_recurrence_cycles_per_p_core": unshared_sa_cycles_per_macroblock,
            "paired_head_shared_qk_cycles_per_p_core": paired_sa_cycles_per_macroblock,
            "qk_gemm_mac_saved_per_p_core": qk_macs_saved_per_macroblock_per_core,
            "qk_sa_cycles_saved_per_p_core": qk_cycles_saved_per_macroblock_per_core,
            "qk_decay_hadamard_fp32_elements_per_p_core": qk_decay_elements_per_macroblock_per_core,
        },
        "schedule": {
            "paired_value_head_stages": [
                "share Q/K projection tiles and compute raw QK^T once",
                "run head-0 FP32 paired-RHS triangular solve on vector unit",
                "use SA to form head-1 K_beta K^T while head-0 solves; vector unit forms each decay-specific A_h",
                "run head-0 post-solve SA work while head-1 solve/vector work is queued, subject to live buffers",
            ],
            "scope": "one SA, one FP32 vector solver, unlimited task queue in the overlap endpoint; non-overlapped GDN vector/SFU and memory work excluded",
        },
        "sensitivity": scenarios,
        "sram_bank_tradeoff": {
            "one_head_serial_scratch_kib": 337,
            "second_head_prefetch_extra_kib": 176,
            "shared_raw_qk_matrix_kib": 16,
            "paired_pipeline_scratch_upper_candidate_kib": 337 + 176 + 16,
            "other_buffer_pools": other_pools,
            "total_banks_one_head_capacity_pack": fixed_non_scratch_banks_capacity_pack + ceil(337 / 64),
            "total_banks_pair_pipeline_capacity_pack": fixed_non_scratch_banks_capacity_pack + ceil((337 + 176 + 16) / 64),
            "total_banks_one_head_conflict_free_weight_pingpong": fixed_non_scratch_banks_conflict_free + ceil(337 / 64),
            "total_banks_pair_pipeline_conflict_free_weight_pingpong": fixed_non_scratch_banks_conflict_free + ceil((337 + 176 + 16) / 64),
            "available_banks_in_4mib": 64,
            "note": "A 64 KiB bank count is a capacity partition only. It does not establish SRAM ports, bank conflicts, prefetch FIFO capacity, or that this overlap schedule fits its scratch live ranges.",
        },
        "limitations": [
            "QK sharing is an algebraically valid implementation optimization but not the operation schedule executed by the Python fallback",
            "The paired pipeline scratch bound conservatively adds a second-head prefetch set and one raw QK tile; overlap live ranges need an event-level buffer audit",
            "The overlap endpoint is a resource-demand bound, not a full event-queue makespan",
            "Elementwise decay multiply is charged to the assumed FP32 vector MAC lanes; pairwise-decay exponent generation and actual SFU/vector mapping are not frozen",
            "All times remain partial Prefill-path sensitivities and exclude other GDN vector/SFU, DRAM/NoC/SRAM stalls, and thermal effects",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"unshared SA recurrence: {unshared_sa_cycles_per_macroblock} cycles/macroblock/core")
    print(f"pair-shared SA recurrence: {paired_sa_cycles_per_macroblock} cycles/macroblock/core")
    print(f"QK MAC saving: {qk_macs_saved_per_macroblock_per_core:,} MAC/macroblock/core")
    print(f"paired pipeline scratch candidate: {337 + 176 + 16} KiB/core")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
