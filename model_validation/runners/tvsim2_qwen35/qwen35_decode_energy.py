"""Action-level Qwen3.5 cached-Decode energy and EDP accounting (P42).

Cycles and external bytes come from audited P40/P41 event cases.  Compute and
local-SRAM actions are rebuilt from the same Decode graph.  Arithmetic and NoC
coefficients remain modeled sensitivities, not measured silicon values.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import PrefillEnergyConfig
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

KIB = 1024
DECODE_PHYSICAL_BANKS_PER_CORE = 67  # inherited P38/P39 full-H P-core; no bank gating assumed


def decode_compute_actions_per_core(ops: list[dict[str, Any]]) -> dict[str, int]:
    actions: Counter[str] = Counter()
    for op in ops:
        kind = op["kind"]
        if kind == "decode_linear":
            actions["linear_fp8_macs"] += op["mac_count"]
        elif kind == "lm_head":
            actions["lm_head_fp8_macs"] += op["mac_count"]
        elif kind in {"decode_gdn_kv_mem", "decode_gdn_state_update", "decode_gdn_y"}:
            actions["gdn_recurrence_macs"] += op["mac_count"]
        elif kind in {"decode_gqa_qk", "decode_gqa_pv"}:
            actions["linear_fp8_macs"] += op["mac_count"]
        elif kind == "decode_gdn_conv":
            # Four-tap depthwise conv plus SiLU: 5 mul, 3 add, one exp/recip proxy per channel.
            actions["bf16_mul_ops"] += 5 * 8192
            actions["bf16_add_ops"] += 3 * 8192
            actions["bf16_exp_recip_ops"] += 8192
        elif kind == "decode_gdn_control":
            # Sigmoid, softplus proxy and exp(A_log), with elementwise add/mul.
            actions["bf16_exp_recip_ops"] += 3 * 32
            actions["bf16_add_ops"] += 32
            actions["bf16_mul_ops"] += 2 * 32
        elif kind == "decode_gdn_qk_norm":
            # Sixteen Q and sixteen K L2 norms, followed by Q's extra sqrt(128) scale.
            actions["bf16_mul_ops"] += 10240
            actions["bf16_add_ops"] += 32 * 127
            actions["bf16_exp_recip_ops"] += 32
        elif kind == "decode_gdn_state_decay":
            actions["fp32_vector_ops"] += 128 * 128
            actions["fp32_exp_ops"] += 1
        elif kind == "decode_gdn_delta":
            actions["fp32_vector_ops"] += 2 * 128
        elif kind == "decode_gdn_gated_norm":
            # y^2, rsqrt/weight scaling, SiLU(z), and final gate; one rsqrt per head.
            actions["bf16_mul_ops"] += 5 * 4096
            actions["bf16_add_ops"] += 32 * 127
            actions["bf16_exp_recip_ops"] += 4096 + 32
        elif kind == "decode_gqa_qk_norm_rope":
            # Twenty 256-wide Q/K RMSNorms plus 64-dimensional partial RoPE.
            actions["bf16_mul_ops"] += 17920
            actions["bf16_add_ops"] += 20 * 255 + 20 * 32 * 2
            actions["bf16_exp_recip_ops"] += 20
        elif kind == "decode_gqa_softmax":
            tokens = op["gemm_n"] if "gemm_n" in op else next(
                ops[dep]["gemm_n"] for dep in op["deps"]
            )
            actions["bf16_compare_ops"] += tokens
            actions["bf16_add_ops"] += 2 * tokens
            actions["bf16_exp_recip_ops"] += tokens + 1
            actions["bf16_narrow_ops"] += tokens
            actions["bf16_mul_ops"] += 256  # online Oacc rescale
        elif kind == "decode_gqa_context":
            actions["bf16_exp_recip_ops"] += 256
            actions["bf16_mul_ops"] += 256
        elif kind == "decode_ffn_h":
            actions["bf16_exp_recip_ops"] += 128
            actions["bf16_mul_ops"] += 2 * 128
        elif kind in {"decode_gdn_residual", "decode_gqa_residual", "decode_ffn_residual"}:
            actions["bf16_add_ops"] += 128
            actions["bf16_narrow_ops"] += 128
        elif kind == "lm_head_consume":
            projection = ops[next(iter(op["deps"]))]
            actions["bf16_compare_ops"] += projection["gemm_m"] * 128
    return dict(actions)


def decode_local_sram_traffic_per_core(ops: list[dict[str, Any]]) -> dict[str, int]:
    read_bytes = 0
    write_bytes = 0
    for op in ops:
        for traffic in op.get("extra_port_traffic", []):
            read_bytes += round(traffic["read_kib"] * KIB)
            write_bytes += round(traffic["write_kib"] * KIB)
    return {
        "read_bytes": read_bytes,
        "write_bytes": write_bytes,
        "total_bytes": read_bytes + write_bytes,
    }


def evaluate_decode_energy(
    case: dict[str, Any],
    actions_per_core: dict[str, int],
    local_traffic_per_core: dict[str, int],
    config: PrefillEnergyConfig = PrefillEnergyConfig(),
    physical_banks_per_core: int = DECODE_PHYSICAL_BANKS_PER_CORE,
) -> dict[str, Any]:
    cores = case["core_count"]
    batch = case["batch"]
    cycles = case["modeled_decode_step_cycles"]
    time_s = cycles / FREQUENCY_HZ
    contract = case["traffic_contract_per_core"]
    parts: Counter[str] = Counter()

    def add(name: str, count: int | float, pj_per_action: float) -> None:
        parts[name] += count * pj_per_action * 1e-12

    add("sa_linear_fp8", cores * actions_per_core.get("linear_fp8_macs", 0), config.fp8_mac_pj)
    add("sa_lm_head_fp8", cores * actions_per_core.get("lm_head_fp8_macs", 0), config.fp8_mac_pj)
    add("sa_gdn_recurrence", cores * actions_per_core.get("gdn_recurrence_macs", 0), config.gdn_recurrence_mac_pj)
    add("fp32_vector", cores * actions_per_core.get("fp32_vector_ops", 0), config.fp32_vector_op_pj)
    add("fp32_exp_sfu", cores * actions_per_core.get("fp32_exp_ops", 0), config.fp32_exp_pj)
    add("bf16_add", cores * actions_per_core.get("bf16_add_ops", 0), config.bf16_add_pj)
    add("bf16_mul", cores * actions_per_core.get("bf16_mul_ops", 0), config.bf16_mul_pj)
    add("bf16_compare", cores * actions_per_core.get("bf16_compare_ops", 0), config.bf16_compare_pj)
    add("bf16_exp_recip_sfu", cores * actions_per_core.get("bf16_exp_recip_ops", 0), config.bf16_exp_recip_pj)
    add("bf16_narrow", cores * actions_per_core.get("bf16_narrow_ops", 0), config.bf16_narrow_pj)
    add("sram_read", cores * local_traffic_per_core["read_bytes"], config.sram_read_pj_per_byte)
    add("sram_write", cores * local_traffic_per_core["write_bytes"], config.sram_write_pj_per_byte)

    body_weight_bytes = contract["body_weight_kib"] * KIB * (1 if case["delivery"] == "broadcast" else cores)
    lm_head_weight_bytes = contract["lm_head_weight_kib"] * KIB * cores
    assert body_weight_bytes + lm_head_weight_bytes == case["dram_weight_bytes"]
    add("dram_body_weight", body_weight_bytes, config.dram_read_pj_per_byte)
    add("dram_lm_head_weight", lm_head_weight_bytes, config.dram_read_pj_per_byte)
    add("dram_activation_read", case["dram_x_bytes"], config.dram_read_pj_per_byte)
    add("dram_gdn_state_read", case["dram_state_read_bytes"], config.dram_read_pj_per_byte)
    add("dram_gqa_kv_read", case["dram_kv_read_bytes"], config.dram_read_pj_per_byte)
    for kind, count in case["write_bytes_by_kind"].items():
        add(f"dram_write_{kind}", count, config.dram_write_pj_per_byte)

    noc_groups = {
        "body_weight": contract["body_weight_kib"],
        "lm_head_weight": contract["lm_head_weight_kib"],
        "activation": contract["activation_read_kib"] + contract["checkpoint_write_kib"],
        "gdn_state": contract["gdn_state_read_kib"] + contract["gdn_state_write_kib"],
        "gqa_kv": contract["gqa_kv_read_kib"] + contract["gqa_kv_append_kib"],
    }
    for name, kib in noc_groups.items():
        add(f"noc_{name}", cores * kib * KIB, config.noc_leaf_pj_per_byte)
    parts["sram_leakage"] += (
        cores
        * physical_banks_per_core
        * config.sram_leakage_mw_per_64kib_bank
        * 1e-3
        * time_s
    )
    breakdown = dict(parts)
    total = sum(breakdown.values())
    dram_read_energy = sum(
        value for name, value in breakdown.items()
        if name.startswith("dram_") and not name.startswith("dram_write_")
    )
    dram_write_energy = sum(value for name, value in breakdown.items() if name.startswith("dram_write_"))
    noc_energy = sum(value for name, value in breakdown.items() if name.startswith("noc_"))
    kv_transport_energy = breakdown["dram_gqa_kv_read"] + breakdown["noc_gqa_kv"]
    return {
        "configuration": case["configuration"],
        "core_count": cores,
        "batch": batch,
        "history_tokens": case["history_tokens"],
        "cycles": cycles,
        "time_s": time_s,
        "energy_j": total,
        "dynamic_energy_j": total - breakdown["sram_leakage"],
        "energy_per_batch_j": total / batch,
        "average_modeled_power_w": total / time_s,
        "edp_j_s": total * time_s,
        "edp_per_batch_j_s": total * time_s / batch,
        "breakdown_j": breakdown,
        "compute_actions_per_core": dict(actions_per_core),
        "local_sram_traffic_per_core": dict(local_traffic_per_core),
        "physical_banks_per_core": physical_banks_per_core,
        "coefficients": asdict(config),
        "noc_energy_share": noc_energy / total,
        "dram_energy_share": (dram_read_energy + dram_write_energy) / total,
        "sram_dynamic_energy_share": (breakdown["sram_read"] + breakdown["sram_write"]) / total,
        "sram_leakage_energy_share": breakdown["sram_leakage"] / total,
        "kv_transport_energy_j": kv_transport_energy,
        "kv_transport_energy_share": kv_transport_energy / total,
    }
