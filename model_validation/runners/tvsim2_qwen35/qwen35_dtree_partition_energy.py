"""Aggregate energy accounting for N/head-partitioned D-core Decode (P44)."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_decode_energy import (
    DECODE_PHYSICAL_BANKS_PER_CORE,
    decode_compute_actions_per_core,
    decode_local_sram_traffic_per_core,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import PrefillEnergyConfig
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

KIB = 1024


def evaluate_dtree_partition_energy(
    case: dict[str, Any],
    ops: list[dict[str, Any]],
    config: PrefillEnergyConfig = PrefillEnergyConfig(),
    physical_banks_per_core: int = DECODE_PHYSICAL_BANKS_PER_CORE,
) -> dict[str, Any]:
    cores = case["core_count"]
    batch = case["batch"]
    cycles = case["modeled_decode_step_cycles"]
    time_s = cycles / FREQUENCY_HZ
    contract = case["traffic_contract_total"]
    actions = decode_compute_actions_per_core(ops)
    local = decode_local_sram_traffic_per_core(ops)
    parts: Counter[str] = Counter()

    def add(name: str, count: int | float, pj_per_action: float) -> None:
        parts[name] += count * pj_per_action * 1e-12

    add("dtree_linear_fp8", actions.get("linear_fp8_macs", 0), config.fp8_mac_pj)
    add("dtree_lm_head_fp8", actions.get("lm_head_fp8_macs", 0), config.fp8_mac_pj)
    add("dtree_gdn_recurrence", actions.get("gdn_recurrence_macs", 0), config.gdn_recurrence_mac_pj)
    add("fp32_vector", actions.get("fp32_vector_ops", 0), config.fp32_vector_op_pj)
    add("fp32_exp_sfu", actions.get("fp32_exp_ops", 0), config.fp32_exp_pj)
    add("bf16_add", actions.get("bf16_add_ops", 0), config.bf16_add_pj)
    add("bf16_mul", actions.get("bf16_mul_ops", 0), config.bf16_mul_pj)
    add("bf16_compare", actions.get("bf16_compare_ops", 0), config.bf16_compare_pj)
    add("bf16_exp_recip_sfu", actions.get("bf16_exp_recip_ops", 0), config.bf16_exp_recip_pj)
    add("bf16_narrow", actions.get("bf16_narrow_ops", 0), config.bf16_narrow_pj)
    add("sram_read", local["read_bytes"], config.sram_read_pj_per_byte)
    add("sram_write", local["write_bytes"], config.sram_write_pj_per_byte)

    add("dram_body_weight", contract["body_weight_kib"] * KIB, config.dram_read_pj_per_byte)
    add("dram_lm_head_weight", contract["lm_head_weight_kib"] * KIB, config.dram_read_pj_per_byte)
    add("dram_activation_read", case["dram_x_bytes"], config.dram_read_pj_per_byte)
    add("dram_gdn_state_read", case["dram_state_read_bytes"], config.dram_read_pj_per_byte)
    add("dram_gqa_kv_read", case["dram_kv_read_bytes"], config.dram_read_pj_per_byte)
    for kind, count in case["write_bytes_by_kind"].items():
        add(f"dram_write_{kind}", count, config.dram_write_pj_per_byte)

    noc_groups = {
        "body_weight": contract["body_weight_kib"],
        "lm_head_weight": contract["lm_head_weight_kib"],
        "activation_checkpoint": contract["activation_read_kib"] + contract["checkpoint_write_kib"],
        "gdn_state": contract["gdn_state_read_kib"] + contract["gdn_state_write_kib"],
        "gqa_kv": contract["gqa_kv_read_kib"] + contract["gqa_kv_append_kib"],
        "linear_activation_input": contract["linear_activation_input_kib"],
    }
    for name, kib in noc_groups.items():
        add(f"noc_{name}", kib * KIB, config.noc_leaf_pj_per_byte)
    parts["sram_leakage"] += (
        cores * physical_banks_per_core * config.sram_leakage_mw_per_64kib_bank * 1e-3 * time_s
    )
    breakdown = dict(parts)
    total = sum(breakdown.values())
    dram_energy = sum(value for name, value in breakdown.items() if name.startswith("dram_"))
    noc_energy = sum(value for name, value in breakdown.items() if name.startswith("noc_"))
    # Decode-side sensitivity only: eight P cores retain the same 67-bank
    # leakage proxy while D computes.  This is not full P-core idle power.
    p8_idle_sram_leakage = (
        8 * physical_banks_per_core * config.sram_leakage_mw_per_64kib_bank * 1e-3 * time_s
    )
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
        "dynamic_edp_per_batch_j_s": (total - breakdown["sram_leakage"]) * time_s / batch,
        "sram_leakage_energy_j": breakdown["sram_leakage"],
        "p8_idle_sram_leakage_energy_j": p8_idle_sram_leakage,
        "energy_with_p8_idle_sram_leakage_j": total + p8_idle_sram_leakage,
        "energy_per_batch_with_p8_idle_sram_leakage_j": (total + p8_idle_sram_leakage) / batch,
        "edp_per_batch_with_p8_idle_sram_leakage_j_s": (total + p8_idle_sram_leakage) * time_s / batch,
        "breakdown_j": breakdown,
        "compute_actions_total": actions,
        "local_sram_traffic_total": local,
        "physical_banks_per_core": physical_banks_per_core,
        "coefficients": asdict(config),
        "noc_energy_share": noc_energy / total,
        "dram_energy_share": dram_energy / total,
        "sram_dynamic_energy_share": (breakdown["sram_read"] + breakdown["sram_write"]) / total,
        "sram_leakage_energy_share": breakdown["sram_leakage"] / total,
        "activation_interconnect_energy_j": breakdown["noc_linear_activation_input"],
    }
