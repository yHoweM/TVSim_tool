"""Action-level Qwen3.5 Prefill energy and EDP accounting (P39).

Compute and local SRAM actions are derived from the P38 graph; DRAM/NoC bytes,
cycles and active-core counts come from audited P38 case JSON.  This is a
modeled-energy comparison, not measured silicon power.  In particular the
NoC coefficient and GDN mixed-precision arithmetic remain sensitivity inputs.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    JOB_OUTPUT_KIB,
)
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

KIB = 1024


@dataclass(frozen=True, slots=True)
class PrefillEnergyConfig:
    fp8_mac_pj: float = 0.22
    gdn_recurrence_mac_pj: float = 0.22
    fp32_vector_op_pj: float = 0.5
    fp32_exp_pj: float = 2.0
    bf16_add_pj: float = 0.11
    bf16_mul_pj: float = 0.21
    bf16_compare_pj: float = 0.067
    bf16_exp_recip_pj: float = 1.05
    bf16_narrow_pj: float = 0.2
    sram_read_pj_per_byte: float = 0.06452703125
    sram_write_pj_per_byte: float = 0.11276171875
    sram_leakage_mw_per_64kib_bank: float = 5.5983
    dram_read_pj_per_byte: float = 5.28
    dram_write_pj_per_byte: float = 5.28
    noc_leaf_pj_per_byte: float = 8.0

    def scaled(self, **changes: float) -> "PrefillEnergyConfig":
        return replace(self, **changes)


GDN_SA_MACS = {
    "qk": 64 * 64 * 128,
    "t_gemm": 64 * 64 * 128,
    "kc_state": 64 * 128 * 128,
    "qd_state": 64 * 128 * 128,
    "intra": 64 * 128 * 64,
    "state_gemm": 128 * 128 * 64,
}
FP32_ELEMENT_OPS = {
    "kv_scale": 2 * 64 * 128,
    "t_decay": 64 * 64,
    "a_decay": 64 * 64,
    "decayed_kbeta": 64 * 128,
    "qd_kd_scale": 2 * 64 * 128,
    "vnew": 64 * 128,
    "state_epilogue": 2 * 128 * 128,
    "output_add": 64 * 128,
}
LINEAR_WEIGHT_KINDS = {
    "input_projection",
    "ba_projection",
    "out_projection",
    "gqa_projection",
    "ffn_gate_up",
    "ffn_down",
    "lm_head",
}


def compute_actions_per_core(ops: list[dict[str, Any]]) -> dict[str, int]:
    actions: Counter[str] = Counter()
    for op in ops:
        kind = op["kind"]
        if kind in LINEAR_WEIGHT_KINDS:
            m = op.get("gemm_m", 8 if kind == "lm_head" else 128)
            actions["linear_fp8_macs"] += op["external_transfer_kib"] * KIB * m
        if kind in GDN_SA_MACS:
            actions["gdn_recurrence_macs"] += GDN_SA_MACS[kind]
        if kind in FP32_ELEMENT_OPS:
            actions["fp32_vector_ops"] += FP32_ELEMENT_OPS[kind]
        if kind == "solve":
            actions["fp32_vector_ops"] += 516096
        if kind in {"t_decay", "a_decay"}:
            actions["fp32_exp_ops"] += 64 * 64
        if kind == "decayed_kbeta":
            actions["fp32_exp_ops"] += 64
        if kind == "output_add" and op.get("fused_yg_gate", False):
            actions["bf16_mul_ops"] += 6 * 64 * 128
            actions["bf16_exp_recip_ops"] += 2 * 64 * 128 + 64
        if kind == "gqa_qk":
            actions["linear_fp8_macs"] += 128 * 256 * 128
        if kind == "gqa_pv":
            actions["linear_fp8_macs"] += 128 * 128 * 128
        if kind == "gqa_softmax":
            actions["bf16_compare_ops"] += 128 * 128
            actions["bf16_add_ops"] += 2 * 128 * 128
            actions["bf16_narrow_ops"] += 128 * 128
            actions["bf16_mul_ops"] += 128 * 256
            actions["bf16_exp_recip_ops"] += 128 * 128 + 128
        if kind == "gqa_context":
            actions["bf16_exp_recip_ops"] += 128 * 256
            actions["bf16_mul_ops"] += 128 * 256
        if kind == "ffn_h":
            actions["bf16_exp_recip_ops"] += 128 * 128
            actions["bf16_mul_ops"] += 128 * 128
        if kind in {"out_residual", "gqa_residual", "ffn_residual"}:
            actions["bf16_add_ops"] += 128 * 128
            actions["bf16_narrow_ops"] += 128 * 128
        if kind == "lm_head_consume":
            actions["bf16_compare_ops"] += 8 * 128
    return dict(actions)


def local_sram_traffic_per_core(ops: list[dict[str, Any]]) -> dict[str, int]:
    """Apply the P33/P34 job/fixed-bank contract plus explicit P38 traffic."""
    read_kib = 0
    write_kib = 0
    job_reads = {
        "kv_scale": 32 + 32 + 1,
        "t_gemm": 32,
        "t_decay": 16 + 16,
        "decayed_kbeta": 32 + 1,
        "solve": 32 + 16 + 32 + 32 + 1,
        "a_decay": 16,
        "qd_kd_scale": 32 + 32 + 1,
        "kc_state": 32,
        "qd_state": 32,
        "vnew": 32 + 32,
        "intra": 16 + 32,
        "state_gemm": 32 + 32,
        "state_epilogue": 64,
        "output_add": 32 + 32,
    }
    for op in ops:
        kind = op["kind"]
        for traffic in op.get("extra_port_traffic", []):
            read_kib += traffic["read_kib"]
            write_kib += traffic["write_kib"]
        if kind in JOB_OUTPUT_KIB:
            write_kib += JOB_OUTPUT_KIB[kind]
        if kind in job_reads:
            read_kib += job_reads[kind]
        if kind == "solve":
            write_kib += 32  # solver staging, in addition to the 64-KiB solve output
        if kind == "qk":
            write_kib += 16
        if kind == "a_decay":
            read_kib += 16
        if kind in {"kc_state", "qd_state"}:
            read_kib += 64
        if kind == "state_epilogue":
            read_kib += 64
            write_kib += 64
        if kind == "output_add" and op.get("fused_yg_gate", False):
            write_kib += 8
        if kind == "out_projection":
            read_kib += 512 + 512
            write_kib += 16 + (512 if op.get("weight_refill", False) else 0)
        if kind == "out_residual":
            read_kib += 16 + 16
            write_kib += 16
    return {
        "read_kib": read_kib,
        "write_kib": write_kib,
        "total_kib": read_kib + write_kib,
    }


def evaluate_prefill_energy(
    case: dict[str, Any],
    actions_per_core: dict[str, int],
    local_traffic_per_core: dict[str, int],
    config: PrefillEnergyConfig = PrefillEnergyConfig(),
) -> dict[str, Any]:
    cores = case["core_count"]
    cycles = case["modeled_first_token_cycles"]
    time_s = cycles / FREQUENCY_HZ
    parts: Counter[str] = Counter()

    def add(name: str, count: int, pj_per_action: float) -> None:
        parts[name] += count * pj_per_action * 1e-12

    add("sa_linear_fp8", cores * actions_per_core.get("linear_fp8_macs", 0), config.fp8_mac_pj)
    add("sa_gdn_recurrence", cores * actions_per_core.get("gdn_recurrence_macs", 0), config.gdn_recurrence_mac_pj)
    add("fp32_vector", cores * actions_per_core.get("fp32_vector_ops", 0), config.fp32_vector_op_pj)
    add("fp32_exp_sfu", cores * actions_per_core.get("fp32_exp_ops", 0), config.fp32_exp_pj)
    add("bf16_add", cores * actions_per_core.get("bf16_add_ops", 0), config.bf16_add_pj)
    add("bf16_mul", cores * actions_per_core.get("bf16_mul_ops", 0), config.bf16_mul_pj)
    add("bf16_compare", cores * actions_per_core.get("bf16_compare_ops", 0), config.bf16_compare_pj)
    add("bf16_exp_recip_sfu", cores * actions_per_core.get("bf16_exp_recip_ops", 0), config.bf16_exp_recip_pj)
    add("bf16_narrow", cores * actions_per_core.get("bf16_narrow_ops", 0), config.bf16_narrow_pj)
    add("sram_read", cores * local_traffic_per_core["read_kib"] * KIB, config.sram_read_pj_per_byte)
    add("sram_write", cores * local_traffic_per_core["write_kib"] * KIB, config.sram_write_pj_per_byte)
    add("dram_read", case["dram_read_bytes"], config.dram_read_pj_per_byte)
    add("dram_write", case["dram_write_bytes"], config.dram_write_pj_per_byte)
    add("noc_leaf", case["noc_leaf_bytes"], config.noc_leaf_pj_per_byte)
    banks = case["physical_capacity"]["banks"]
    parts["sram_leakage"] += (
        cores
        * banks
        * config.sram_leakage_mw_per_64kib_bank
        * 1e-3
        * time_s
    )
    breakdown = dict(parts)
    total = sum(breakdown.values())
    return {
        "configuration": case["configuration"],
        "core_count": cores,
        "cycles": cycles,
        "time_s": time_s,
        "energy_j": total,
        "energy_per_batch_j": total / cores,
        "average_modeled_power_w": total / time_s,
        "edp_j_s": total * time_s,
        "edp_per_batch_j_s": total * time_s / cores,
        "breakdown_j": breakdown,
        "compute_actions_per_core": dict(actions_per_core),
        "local_sram_traffic_per_core": dict(local_traffic_per_core),
        "coefficients": asdict(config),
        "noc_energy_share": breakdown["noc_leaf"] / total,
        "dram_energy_share": (breakdown["dram_read"] + breakdown["dram_write"]) / total,
        "sram_dynamic_energy_share": (breakdown["sram_read"] + breakdown["sram_write"]) / total,
    }


def sensitivity_configs() -> dict[str, PrefillEnergyConfig]:
    base = PrefillEnergyConfig()
    return {
        "nominal": base,
        "noc_4pj_B": base.scaled(noc_leaf_pj_per_byte=4.0),
        "noc_16pj_B": base.scaled(noc_leaf_pj_per_byte=16.0),
        "dram_7_04pj_B": base.scaled(dram_read_pj_per_byte=7.04, dram_write_pj_per_byte=7.04),
        "fp8_0_17pj": base.scaled(fp8_mac_pj=0.17, gdn_recurrence_mac_pj=0.17),
        "fp8_0_26pj": base.scaled(fp8_mac_pj=0.26, gdn_recurrence_mac_pj=0.26),
        "sram_dynamic_2x": base.scaled(
            sram_read_pj_per_byte=2 * base.sram_read_pj_per_byte,
            sram_write_pj_per_byte=2 * base.sram_write_pj_per_byte,
        ),
        "sram_leakage_0": base.scaled(sram_leakage_mw_per_64kib_bank=0.0),
        "sram_leakage_2x": base.scaled(
            sram_leakage_mw_per_64kib_bank=2 * base.sram_leakage_mw_per_64kib_bank
        ),
        "fp32_vector_1pj": base.scaled(fp32_vector_op_pj=1.0, fp32_exp_pj=4.0),
    }
