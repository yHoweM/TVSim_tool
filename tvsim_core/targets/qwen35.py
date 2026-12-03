"""Macro-event capacity, traffic and energy audit for Qwen3.5-9B prefill.

This is the executable counterpart of P17--P20.  It models the explicitly
specified head/tile streaming schedules; it is not a cycle-accurate RTL model.
SA cycles are ideal MAC-occupancy lower bounds and exclude dependency bubbles,
triangular-solve/vector delays, DRAM efficiency and NoC/SRAM backpressure.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

KIB = 1024
MIB = KIB * KIB
SA_MACS_PER_CYCLE = 128 * 128
FREQUENCY_HZ = 500_000_000
MACROBLOCKS_PER_BATCH = 8
P_CORES = 8
GDN_LAYERS = 24
GQA_LAYERS = 8
LAYER_TRANSITIONS = 31
GDN_OUTER_MACROBLOCK_TOKENS = 128
GDN_REFERENCE_CHUNK_TOKENS = 64

# Logical high-water marks from the P17--P19 streaming schedules.
GDN_SRAM_KIB = 3776
GQA_SRAM_KIB = 3330
FFN_SRAM_KIB = {"stream_downacc": 1744, "full_h": 2240}


@dataclass(frozen=True, slots=True)
class Qwen35PrefillConfig:
    """Fixed 8P/B8/L1024 audit configuration."""

    sp_mib: float = 4.0
    ffn_mode: str = "full_h"
    mac_pj: float = 0.22
    dram_pj_per_byte: float = 5.28
    sram_leakage_mw_per_64kib_bank: float = 5.5983

    def __post_init__(self) -> None:
        if self.sp_mib <= 0:
            raise ValueError("sp_mib must be positive")
        if self.ffn_mode not in FFN_SRAM_KIB:
            raise ValueError(f"unknown FFN mode {self.ffn_mode!r}")
        if min(self.mac_pj, self.dram_pj_per_byte, self.sram_leakage_mw_per_64kib_bank) < 0:
            raise ValueError("energy coefficients must be non-negative")


def _linear_weight_bytes_gdn() -> int:
    ffn = 3 * 4096 * 12288
    return (
        4096 * 8192  # QKV
        + 4096 * 4096  # Z
        + 2 * 4096 * 32  # b/a
        + 4096 * 4096  # Out
        + ffn
    )


def _linear_weight_bytes_gqa() -> int:
    ffn = 3 * 4096 * 12288
    return (
        2 * 4096 * 4096  # Q/Gate
        + 2 * 4096 * 1024  # K/V
        + 4096 * 4096  # O
        + ffn
    )


def _ideal_cycles_per_core() -> dict[str, int]:
    ffn = 96 * 2 * 4096 + 96 * 32 * 128
    gdn = (
        64 * 4096  # QKV
        + 32 * 4096  # Z
        + 4096  # packed b/a, N=64
        + 32 * 4096  # Out
        + 32 * 6 * 128  # six recurrent GEMMs per V head
        + ffn
    )
    gqa_by_macroblock = tuple(
        80 * 4096  # Q/Gate/K/V
        + 32 * 4096  # O
        + 16 * (m + 1) * 512  # causal QK/PV
        + ffn
        for m in range(MACROBLOCKS_PER_BATCH)
    )
    # LM Head: 1940 N tiles over 8P; two cores receive 243 tiles.
    lm_head_critical = 243 * 4096
    return {
        "gdn_per_macroblock": gdn,
        "gqa_by_macroblock": gqa_by_macroblock,
        "body": GDN_LAYERS * MACROBLOCKS_PER_BATCH * gdn
        + GQA_LAYERS * sum(gqa_by_macroblock),
        "lm_head_critical": lm_head_critical,
        "total": GDN_LAYERS * MACROBLOCKS_PER_BATCH * gdn
        + GQA_LAYERS * sum(gqa_by_macroblock)
        + lm_head_critical,
    }


def _sa_cycles(k: int, *, m: int = 128, n: int = 128) -> int:
    """First-order systolic wavefront proxy; one fill/drain per GEMM call."""
    return k + m + n - 2


def _gdn_reference_chunk_gemms() -> tuple[tuple[int, int, int], ...]:
    """Return (M, N, K) for the six main GEMMs in a 64-token GDN chunk.

    Shapes follow the Hugging Face Qwen3.5 chunk fallback with K/V head
    dimensions of 128. These are algorithm-level reference shapes, not a claim
    about the schedule of a specialized fused device kernel.
    """
    c = GDN_REFERENCE_CHUNK_TOKENS
    d = 128
    return (
        (c, c, d),       # k_beta @ key.T
        (c, c, d),       # query @ key.T
        (c, d, d),       # k_cumdecay @ recurrent_state
        (c, d, d),       # query_decay @ recurrent_state
        (c, d, c),       # intra_chunk_attn @ new_values
        (d, d, c),       # key_decay.T @ new_values
    )


def _gdn_reference_chunk_macs() -> int:
    return sum(m * n * k for m, n, k in _gdn_reference_chunk_gemms())


def _gdn_reference_chunk_sa_cycles() -> int:
    return sum(
        _sa_cycles(k, m=m, n=n)
        for m, n, k in _gdn_reference_chunk_gemms()
    )


def _vector_cycles(elements: int) -> int:
    """Four 128-element BF16 lanes, II=1 and a two-cycle base latency."""
    return (elements + 511) // 512 + 2


def _sfu_cycles(elements: int) -> int:
    """512 SFU pipelines, II=1 and the calibrated five-stage latency."""
    return (elements + 511) // 512 + 5


def _online_softmax_cycles() -> int:
    """Serialized max/sub/exp/sum/recip/convert/Oacc-rescale proxy."""
    return (
        2 * _vector_cycles(128 * 128)  # running max and subtraction
        + _sfu_cycles(128 * 128)  # exp
        + _vector_cycles(128 * 128)  # running sum
        + _sfu_cycles(128)  # reciprocal
        + _vector_cycles(128 * 128)  # P conversion
        + _vector_cycles(128 * 256)  # Oacc rescale
    )


def _macro_cycles_per_core(ffn_mode: str) -> dict[str, Any]:
    """Tier-1 timing with SA fill/drain and selected vector/SFU operations.

    GDN triangular solves and GDN vector/SFU timing remain separate work.  The
    online-softmax and FFN SiLU chains are conservatively serialized with SA.
    """
    ffn_silu = 96 * (_sfu_cycles(128 * 128) + _vector_cycles(128 * 128))
    gate_up = 96 * 2 * _sa_cycles(4096)
    if ffn_mode == "full_h":
        down = 32 * _sa_cycles(12288)
    else:
        down = 96 * 32 * _sa_cycles(128)
    ffn = gate_up + down + ffn_silu
    gdn = (
        64 * _sa_cycles(4096)  # QKV
        + 32 * _sa_cycles(4096)  # Z
        + _sa_cycles(4096, n=64)  # packed b/a
        + 32 * _sa_cycles(4096)  # Out
        + 32 * 6 * _sa_cycles(128)  # recurrent GEMMs
        + ffn
    )
    qk_pv_softmax = _sa_cycles(256) + 2 * _sa_cycles(128) + _online_softmax_cycles()
    gate_output = 16 * (_sfu_cycles(128 * 256) + _vector_cycles(128 * 256))
    gqa_by_macroblock = tuple(
        80 * _sa_cycles(4096)  # Q/Gate/K/V
        + 32 * _sa_cycles(4096)  # O
        + 16 * (m + 1) * qk_pv_softmax
        + gate_output
        + ffn
        for m in range(MACROBLOCKS_PER_BATCH)
    )
    lm_head_critical = 243 * _sa_cycles(4096, m=8)
    body = GDN_LAYERS * MACROBLOCKS_PER_BATCH * gdn + GQA_LAYERS * sum(gqa_by_macroblock)
    return {
        "assumptions": {
            "sa": "K+M+N-2 per continuous GEMM call",
            "vector": "512 BF16 elements/cycle, II=1, two-cycle latency",
            "sfu": "512 elements/cycle, II=1, five-cycle latency",
            "online_softmax_serialized_cycles_per_q_head_kv_tile": _online_softmax_cycles(),
            "ffn_silu_serialized_cycles_per_macroblock": ffn_silu,
            "not_included": "GDN triangular solve and GDN vector/SFU; all DRAM/NoC/SRAM backpressure",
        },
        "gdn_per_macroblock": gdn,
        "gqa_by_macroblock": gqa_by_macroblock,
        "body": body,
        "lm_head_critical": lm_head_critical,
        "total": body + lm_head_critical,
    }


def _mac_count() -> int:
    gdn_linear = _linear_weight_bytes_gdn() * 128
    gdn_recurrent = 32 * 6 * 128**3
    gdn_macroblock = gdn_linear + gdn_recurrent
    gqa_attention = tuple(
        16 * (m + 1) * (2 * 128 * 128 * 256) for m in range(MACROBLOCKS_PER_BATCH)
    )
    body_per_core = (
        GDN_LAYERS * MACROBLOCKS_PER_BATCH * gdn_macroblock
        + GQA_LAYERS
        * sum(_linear_weight_bytes_gqa() * 128 + attention for attention in gqa_attention)
    )
    lm_head = 8 * 4096 * 248320
    return P_CORES * body_per_core + lm_head


def retained_x_macroblocks(sp_mib: float) -> int:
    """Return how many next-layer X macroblocks can remain on chip.

    The final current-X buffer is always reusable for one retained output.
    Additional 512 KiB slots come only from capacity above the GDN high-water
    mark.  This gives 1/3/5/8 retained blocks at SP=4/5/6/8 MiB.
    """
    spare_kib = int(sp_mib * KIB) - GDN_SRAM_KIB
    if spare_kib < 0:
        raise ValueError("SP is below the GDN logical high-water mark")
    return min(MACROBLOCKS_PER_BATCH, 1 + spare_kib // 512)


def audit_prefill(config: Qwen35PrefillConfig) -> dict[str, Any]:
    required_kib = max(GDN_SRAM_KIB, GQA_SRAM_KIB, FFN_SRAM_KIB[config.ffn_mode])
    capacity_kib = int(config.sp_mib * KIB)
    if capacity_kib < required_kib:
        raise ValueError(f"SP={config.sp_mib} MiB is below required {required_kib} KiB")
    retained = retained_x_macroblocks(config.sp_mib)
    checkpoint_blocks = MACROBLOCKS_PER_BATCH - retained

    weight_body = P_CORES * (
        GDN_LAYERS * MACROBLOCKS_PER_BATCH * _linear_weight_bytes_gdn()
        + GQA_LAYERS * MACROBLOCKS_PER_BATCH * _linear_weight_bytes_gqa()
    )
    weight_lm_head = 4096 * 248320
    weight_read = weight_body + weight_lm_head
    activation_initial = P_CORES * 4 * MIB
    activation_checkpoint_read = (
        P_CORES * LAYER_TRANSITIONS * checkpoint_blocks * 512 * KIB
    )
    activation_checkpoint_write = activation_checkpoint_read
    gdn_state_write = P_CORES * GDN_LAYERS * 2 * MIB
    kv_write = P_CORES * GQA_LAYERS * 2 * MIB
    conv_history_write = P_CORES * GDN_LAYERS * 24 * KIB
    dram_total = (
        weight_read
        + activation_initial
        + activation_checkpoint_read
        + activation_checkpoint_write
        + gdn_state_write
        + kv_write
        + conv_history_write
    )

    cycles = _ideal_cycles_per_core()
    macro_cycles = _macro_cycles_per_core(config.ffn_mode)
    total_cycles = cycles["total"]
    total_macro_cycles = macro_cycles["total"]
    ttft_s = total_cycles / FREQUENCY_HZ
    ttft_macro_s = total_macro_cycles / FREQUENCY_HZ
    mac_count = _mac_count()
    mac_energy_j = mac_count * config.mac_pj * 1e-12
    dram_energy_j = dram_total * config.dram_pj_per_byte * 1e-12
    p_sram_mib = P_CORES * config.sp_mib
    leakage_w = p_sram_mib * 16 * config.sram_leakage_mw_per_64kib_bank / 1000
    leakage_energy_j = leakage_w * ttft_s
    leakage_energy_macro_j = leakage_w * ttft_macro_s
    partial_energy_j = mac_energy_j + dram_energy_j + leakage_energy_j
    partial_energy_macro_j = mac_energy_j + dram_energy_j + leakage_energy_macro_j

    return {
        "schema": "tvsim.qwen35_prefill_macro_event.v2",
        "model_scope": "P17-P20 logical streaming audit with ideal and Tier-1 macro timing",
        "config": {
            "p_cores": P_CORES,
            "d_cores_gated": 8,
            "batch": 8,
            "input_tokens": 1024,
            "sa_shape": [128, 128],
            "frequency_mhz": 500,
            "sp_mib_per_p_core": config.sp_mib,
            "ffn_mode": config.ffn_mode,
            "mac_pj": config.mac_pj,
            "dram_pj_per_byte": config.dram_pj_per_byte,
        },
        "sram": {
            "required_logical_kib_per_core": required_kib,
            "capacity_kib_per_core": capacity_kib,
            "logical_headroom_kib_per_core": capacity_kib - required_kib,
            "stage_kib": {
                "gdn": GDN_SRAM_KIB,
                "gqa": GQA_SRAM_KIB,
                "ffn": FFN_SRAM_KIB[config.ffn_mode],
            },
            "retained_next_layer_x_macroblocks_per_core": retained,
            "checkpoint_macroblocks_per_core_per_transition": checkpoint_blocks,
            "p_side_total_mib": p_sram_mib,
            "leakage_w_sensitivity": leakage_w,
        },
        "cycles": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in cycles.items()
        },
        "macro_cycles": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in macro_cycles.items()
        },
        "ttft_ideal_s": ttft_s,
        "ttft_macro_s": ttft_macro_s,
        "mac_count": mac_count,
        "ideal_aggregate_mac_utilization_including_lm_head": (
            mac_count / (total_cycles * P_CORES * SA_MACS_PER_CYCLE)
        ),
        "dram_bytes": {
            "weight_read": weight_read,
            "activation_initial_read": activation_initial,
            "activation_checkpoint_read": activation_checkpoint_read,
            "activation_checkpoint_write": activation_checkpoint_write,
            "gdn_final_state_write": gdn_state_write,
            "gqa_kv_write": kv_write,
            "gdn_conv_history_write": conv_history_write,
            "total": dram_total,
        },
        "energy_j": {
            "mac_estimated": mac_energy_j,
            "dram_estimated": dram_energy_j,
            "p_sram_leakage_sensitivity": leakage_energy_j,
            "p_sram_leakage_macro_sensitivity": leakage_energy_macro_j,
            "partial_total": partial_energy_j,
            "partial_total_macro": partial_energy_macro_j,
            "scope": "MAC+DRAM+P-SRAM leakage; excludes SRAM/NoC dynamic, vector/SFU and other leakage",
        },
    }


def audit_prefill_gdn_chunk64_rebaseline(
    config: Qwen35PrefillConfig,
) -> dict[str, Any]:
    """Rebaseline P21/P22's GDN recurrence for two reference 64-token chunks.

    The original audit remains available unchanged as the historical P21/P22
    result. This function adjusts only the six main GDN GEMMs to the current
    Hugging Face fallback chunk shapes. It intentionally does not estimate the
    triangular solves, FP32 energy, vector/SFU work, memory service, or stalls.
    """
    original = audit_prefill(config)
    result = deepcopy(original)

    chunks_per_macroblock = GDN_OUTER_MACROBLOCK_TOKENS // GDN_REFERENCE_CHUNK_TOKENS
    if GDN_OUTER_MACROBLOCK_TOKENS % GDN_REFERENCE_CHUNK_TOKENS:
        raise ValueError("outer macroblock must contain whole reference chunks")

    old_recurrent_macs_per_macroblock = 32 * 6 * 128**3
    new_recurrent_macs_per_macroblock = (
        32 * chunks_per_macroblock * _gdn_reference_chunk_macs()
    )
    old_recurrent_ideal_cycles_per_macroblock = 32 * 6 * 128
    new_recurrent_ideal_cycles_per_macroblock = (
        new_recurrent_macs_per_macroblock // SA_MACS_PER_CYCLE
    )

    old_recurrent_sa_cycles_per_macroblock = 32 * 6 * _sa_cycles(128)
    new_recurrent_sa_cycles_per_macroblock = (
        32 * chunks_per_macroblock * _gdn_reference_chunk_sa_cycles()
    )

    macroblocks_per_core = GDN_LAYERS * MACROBLOCKS_PER_BATCH
    total_mac_delta = (
        new_recurrent_macs_per_macroblock - old_recurrent_macs_per_macroblock
    ) * macroblocks_per_core * P_CORES
    ideal_cycle_delta = (
        new_recurrent_ideal_cycles_per_macroblock
        - old_recurrent_ideal_cycles_per_macroblock
    ) * macroblocks_per_core
    macro_cycle_delta = (
        new_recurrent_sa_cycles_per_macroblock
        - old_recurrent_sa_cycles_per_macroblock
    ) * macroblocks_per_core

    result["schema"] = "tvsim.qwen35_gdn_chunk64_rebaseline.v1"
    result["model_scope"] = (
        "P24: P21/P22 prefill audit with only the six GDN recurrence GEMMs "
        "recounted for two 64-token reference chunks per 128-token macroblock"
    )
    result["config"]["gdn_outer_macroblock_tokens"] = GDN_OUTER_MACROBLOCK_TOKENS
    result["config"]["gdn_reference_chunk_tokens"] = GDN_REFERENCE_CHUNK_TOKENS
    result["config"]["gdn_chunks_per_outer_macroblock"] = chunks_per_macroblock

    result["cycles"]["gdn_per_macroblock"] += ideal_cycle_delta // macroblocks_per_core
    result["cycles"]["body"] += ideal_cycle_delta
    result["cycles"]["total"] += ideal_cycle_delta
    result["ttft_ideal_s"] = result["cycles"]["total"] / FREQUENCY_HZ

    result["macro_cycles"]["gdn_per_macroblock"] += (
        macro_cycle_delta // macroblocks_per_core
    )
    result["macro_cycles"]["body"] += macro_cycle_delta
    result["macro_cycles"]["total"] += macro_cycle_delta
    result["ttft_macro_s"] = result["macro_cycles"]["total"] / FREQUENCY_HZ

    result["mac_count"] += total_mac_delta
    result["ideal_aggregate_mac_utilization_including_lm_head"] = (
        result["mac_count"]
        / (result["cycles"]["total"] * P_CORES * SA_MACS_PER_CYCLE)
    )
    mac_energy_j = result["mac_count"] * config.mac_pj * 1e-12
    dram_energy_j = result["energy_j"]["dram_estimated"]
    leakage_w = result["sram"]["leakage_w_sensitivity"]
    leakage_energy_j = leakage_w * result["ttft_ideal_s"]
    leakage_energy_macro_j = leakage_w * result["ttft_macro_s"]
    result["energy_j"].update(
        {
            "mac_estimated": mac_energy_j,
            "p_sram_leakage_sensitivity": leakage_energy_j,
            "p_sram_leakage_macro_sensitivity": leakage_energy_macro_j,
            "partial_total": mac_energy_j + dram_energy_j + leakage_energy_j,
            "partial_total_macro": (
                mac_energy_j + dram_energy_j + leakage_energy_macro_j
            ),
            "scope": (
                "Nominal FP8 MAC coefficient + DRAM + P-SRAM leakage; GDN "
                "fallback arithmetic is FP32 and has no calibrated energy coefficient"
            ),
        }
    )

    result["gdn_chunk_rebaseline"] = {
        "algorithm_source": (
            "Hugging Face Transformers Qwen3.5 modeling_qwen3_5.py, "
            "torch_chunk_gated_delta_rule fallback, default chunk_size=64"
        ),
        "algorithm_source_url": (
            "https://github.com/huggingface/transformers/blob/"
            "42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/"
            "src/transformers/models/qwen3_5/modeling_qwen3_5.py"
        ),
        "gemm_shapes_m_n_k_per_chunk": [
            {"M": m, "N": n, "K": k}
            for m, n, k in _gdn_reference_chunk_gemms()
        ],
        "main_gemm_macs_per_chunk_per_value_head": _gdn_reference_chunk_macs(),
        "main_gemm_sa_wavefront_cycles_per_chunk_per_value_head": (
            _gdn_reference_chunk_sa_cycles()
        ),
        "old_main_gemm_macs_per_128_token_macroblock_per_core": (
            old_recurrent_macs_per_macroblock
        ),
        "new_main_gemm_macs_per_128_token_macroblock_per_core": (
            new_recurrent_macs_per_macroblock
        ),
        "old_main_gemm_sa_cycles_per_128_token_macroblock_per_core": (
            old_recurrent_sa_cycles_per_macroblock
        ),
        "new_main_gemm_sa_cycles_per_128_token_macroblock_per_core": (
            new_recurrent_sa_cycles_per_macroblock
        ),
        "triangular_solve_cycles_included": False,
        "fp32_fallback_arithmetic_energy_calibrated": False,
        "specialized_kernel_schedule_confirmed": False,
    }
    result["limitations"] = [
        "Only the six main GDN GEMMs are re-counted; triangular solves and GDN vector/SFU remain untimed",
        "DRAM efficiency, DRAM latency, NoC/SRAM service and backpressure remain untimed",
        "Reference fallback promotes Q/K/V/beta/decay chunk arithmetic to FP32; the nominal FP8 MAC energy coefficient is not a calibrated GDN energy model",
        "Qwen3.5 may dispatch to a specialized kernel; the 64-token fallback is the reproducible algorithm baseline, not a verified production-kernel schedule",
        "The 3.776 MiB/core P17 logical SRAM high-water mark is not recomputed for 64-token subchunks",
    ]
    return result
