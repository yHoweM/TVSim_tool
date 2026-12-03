"""Capacity-residency transforms and physical accounting for P/D SRAM DSE.

Only a capacity threshold that changes the graph can change event timing or
traffic.  Other capacity points are static-leakage/area sensitivities.
"""
from __future__ import annotations

from copy import deepcopy
from math import ceil
import re
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import GDN_LAYERS
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_energy import (
    evaluate_dtree_partition_energy,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    BANK_KIB,
    P8_IDLE_SRAM_BANKS,
    PhysicalCalibrations,
    audited_d_area,
    dtree_sram_organization,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import PrefillEnergyConfig
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

P_BASELINE_BANKS = 67
P_X_MACROBLOCKS = 8
P_X_MACROBLOCK_KIB = 512
P_BODY_LAYERS = 32
P_FULL_X_BANKS = P_BASELINE_BANKS + (P_X_MACROBLOCKS - 1) * P_X_MACROBLOCK_KIB // BANK_KIB
LAYER_NAME = re.compile(r"^L(?P<layer>\d+)_")


def _layer(op: dict[str, Any]) -> int:
    match = LAYER_NAME.match(op["name"])
    if match is None:
        raise ValueError(f"operation has no layer prefix: {op['name']}")
    return int(match.group("layer"))


def apply_p_x_residency(ops: list[dict[str, Any]], banks: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep all eight X macroblocks on chip only when the full-H peak fits."""
    if banks < P_BASELINE_BANKS:
        raise ValueError("full-H dual-input-group mapping requires at least 67 banks per P core")
    transformed = deepcopy(ops)
    resident = banks >= P_FULL_X_BANKS
    eliminated_loads = 0
    eliminated_stores = 0
    if resident:
        for op in transformed:
            if op["kind"] == "x_load" and _layer(op) > 0:
                op["external_transfer_kib"] = 0
                op["extra_port_traffic"] = []
                op["capacity_residency"] = "on_chip_x_from_previous_layer"
                eliminated_loads += 1
            elif op["kind"] == "x_store" and _layer(op) < P_BODY_LAYERS - 1:
                op["external_transfer_kib"] = 0
                op["extra_port_traffic"] = []
                op["capacity_residency"] = "on_chip_x_for_next_layer"
                eliminated_stores += 1
    metadata = {
        "banks_per_core": banks,
        "capacity_kib_per_core": banks * BANK_KIB,
        "full_x_resident": resident,
        "full_x_required_banks_per_core": P_FULL_X_BANKS,
        "full_x_required_capacity_kib_per_core": P_FULL_X_BANKS * BANK_KIB,
        "baseline_live_set_kib_per_core": P_BASELINE_BANKS * BANK_KIB,
        "additional_x_live_set_kib_per_core": (P_X_MACROBLOCKS - 1) * P_X_MACROBLOCK_KIB,
        "eliminated_intermediate_x_loads_per_core": eliminated_loads,
        "eliminated_intermediate_x_stores_per_core": eliminated_stores,
        "initial_x_loads_retained_per_core": P_X_MACROBLOCKS if resident else P_BODY_LAYERS * P_X_MACROBLOCKS,
        "final_x_stores_retained_per_core": P_X_MACROBLOCKS if resident else P_BODY_LAYERS * P_X_MACROBLOCKS,
        "timing_scope": "graph-changing event replay" if resident else "unchanged graph; static area/leakage sensitivity only",
    }
    return transformed, metadata


def apply_d_state_residency(ops: list[dict[str, Any]], cached_layers: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Model a warm Decode step with the first N GDN layer states resident."""
    if not 0 <= cached_layers <= GDN_LAYERS:
        raise ValueError("cached GDN layer count must be between zero and 24")
    gdn_layer_ids = [layer for layer in range(P_BODY_LAYERS) if layer % 4 != 3]
    selected = set(gdn_layer_ids[:cached_layers])
    transformed = deepcopy(ops)
    eliminated_reads = 0
    eliminated_writes = 0
    for op in transformed:
        if op["kind"] not in {"gdn_state_read", "gdn_state_store"} or _layer(op) not in selected:
            continue
        op["external_transfer_kib"] = 0
        op["extra_port_traffic"] = []
        op["capacity_residency"] = "warm_on_chip_gdn_state"
        if op["kind"] == "gdn_state_read":
            eliminated_reads += 1
        else:
            eliminated_writes += 1
    metadata = {
        "cached_gdn_layers": cached_layers,
        "cached_layer_ids": sorted(selected),
        "cache_state": "warm; previous-token state is already resident",
        "eliminated_state_read_operations": eliminated_reads,
        "eliminated_state_store_operations": eliminated_writes,
        "timing_scope": "graph-changing warm-Decode event replay" if cached_layers else "baseline cold-DRAM-state Decode event replay",
    }
    return transformed, metadata


def d_state_cache_organization(
    core_count: int,
    cached_layers: int,
    batch: int = 8,
    extra_static_banks: int = 0,
) -> dict[str, Any]:
    """Allocate per-layer state buffers while retaining all other base buffers."""
    if not 0 <= cached_layers <= GDN_LAYERS:
        raise ValueError("cached GDN layer count must be between zero and 24")
    if extra_static_banks < 0:
        raise ValueError("extra static bank count cannot be negative")
    baseline = dtree_sram_organization(core_count, batch)
    cores = []
    for base in baseline["per_core"]:
        per_layer_state_kib = base["gdn_state_kib"] + base["conv_history_kib"]
        transient_kib = per_layer_state_kib if cached_layers < GDN_LAYERS else 0
        required_kib = (
            cached_layers * per_layer_state_kib
            + transient_kib
            + base["kv_buffer_kib"]
            + base["weight_fifo_kib"]
            + base["stream_tile_buffer_kib"]
        )
        banks = ceil(required_kib / BANK_KIB)
        cores.append({
            "core": base["core"],
            "cached_state_layers": cached_layers,
            "state_kib_per_cached_layer": per_layer_state_kib,
            "transient_state_buffer_kib": transient_kib,
            "kv_buffer_kib": base["kv_buffer_kib"],
            "weight_fifo_kib": base["weight_fifo_kib"],
            "stream_tile_buffer_kib": base["stream_tile_buffer_kib"],
            "private_required_kib": required_kib,
            "private_banks": banks,
            "private_capacity_kib": banks * BANK_KIB,
            "private_fragmentation_kib": banks * BANK_KIB - required_kib,
        })
    private_banks = sum(core["private_banks"] for core in cores)
    total_banks = private_banks + baseline["shared_activation_banks"] + extra_static_banks
    return {
        "scope": "warm Decode GDN-layer residency plus streaming KV and shared activation working set",
        "bank_contract": baseline["bank_contract"],
        "batch": batch,
        "core_count": core_count,
        "cached_gdn_layers": cached_layers,
        "per_core": cores,
        "private_required_kib": sum(core["private_required_kib"] for core in cores),
        "private_banks": private_banks,
        "shared_activation_required_kib": baseline["shared_activation_required_kib"],
        "shared_activation_capacity_kib": baseline["shared_activation_capacity_kib"],
        "shared_activation_banks": baseline["shared_activation_banks"],
        "extra_static_banks": extra_static_banks,
        "total_banks": total_banks,
        "total_capacity_kib": total_banks * BANK_KIB,
        "baseline_total_banks": baseline["total_banks"],
        "lifetime": "cached state persists across tokens; uncached layers share one transient state buffer; KV still streams from DRAM",
        "limitation": "capacity/allocation proxy; cached-state address mapping, bank-level schedule and NoC topology are not closed",
    }


def audited_d_capacity_area(
    core_count: int,
    trees_per_core: int,
    organization: dict[str, Any],
    calibrations: PhysicalCalibrations,
) -> dict[str, Any]:
    base = audited_d_area(core_count, trees_per_core, organization["batch"], calibrations)
    sram = organization["total_banks"] * calibrations.sram_bank_area_mm2
    breakdown = dict(base["breakdown_mm2"], sram=sram)
    return {
        **base,
        "sram_banks": organization["total_banks"],
        "breakdown_mm2": breakdown,
        "total_mm2": sum(breakdown.values()),
    }


def evaluate_d_capacity_energy(
    case: dict[str, Any],
    ops: list[dict[str, Any]],
    organization: dict[str, Any],
    config: PrefillEnergyConfig,
    calibrations: PhysicalCalibrations,
) -> dict[str, Any]:
    """Recompute dynamic terms from the transformed graph and exact total banks."""
    dynamic_proxy = evaluate_dtree_partition_energy(
        case, ops, config, physical_banks_per_core=0
    )
    dynamic = dynamic_proxy["dynamic_energy_j"]
    time_s = case["modeled_decode_step_cycles"] / FREQUENCY_HZ
    sram_leakage = organization["total_banks"] * calibrations.sram_bank_leakage_w * time_s
    tree_leakage = (
        case["core_count"] * case["trees_per_core"] * calibrations.dtree_leakage_w * time_s
    )
    energy = dynamic + sram_leakage + tree_leakage
    p8_idle = P8_IDLE_SRAM_BANKS * calibrations.sram_bank_leakage_w * time_s
    return {
        "configuration": case["configuration"],
        "core_count": case["core_count"],
        "batch": case["batch"],
        "history_tokens": case["history_tokens"],
        "cycles": case["modeled_decode_step_cycles"],
        "time_s": time_s,
        "dynamic_energy_j": dynamic,
        "sram_leakage_energy_j": sram_leakage,
        "dtree_leakage_energy_j": tree_leakage,
        "energy_j": energy,
        "energy_per_batch_j": energy / case["batch"],
        "edp_j_s": energy * time_s,
        "edp_per_batch_j_s": energy * time_s / case["batch"],
        "p8_idle_sram_leakage_energy_j": p8_idle,
        "energy_with_p8_idle_sram_leakage_j": energy + p8_idle,
        "edp_per_batch_with_p8_idle_sram_leakage_j_s": (energy + p8_idle) * time_s / case["batch"],
        "breakdown_j": dynamic_proxy["breakdown_j"],
        "compute_actions_total": dynamic_proxy["compute_actions_total"],
        "local_sram_traffic_total": dynamic_proxy["local_sram_traffic_total"],
        "coefficients": dynamic_proxy["coefficients"],
        "accounting": "transformed-graph dynamic actions + exact total-bank SRAM leakage + D-tree leakage; no OpenSTA dynamic power added",
    }
