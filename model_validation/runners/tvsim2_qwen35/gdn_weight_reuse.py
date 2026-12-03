"""Static cross-macroblock weight residency and 8P broadcast accounting (P36).

Only 512-KiB Q/K/V/Z and Out weight tiles are candidates.  The packed 256-KiB
b/a weight remains streamed.  Residency is static within one GDN layer: the
first macroblock is a cold miss and macroblocks 1--7 are hits.  Cached tiles use
eight dedicated 64-KiB banks so refill and SA reads have explicit port service.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_input_path import INPUT_WEIGHT_KIB

CACHE_TILE_KIB = 512
CACHE_TILE_BANKS = 8
CACHE_BANK_KIB = 64
INPUT_WEIGHT_IDS = tuple(
    (projection, group, head)
    for group in range(16)
    for projection, head in (
        ("q", group),
        ("k", group),
        ("v", 2 * group),
        ("v", 2 * group + 1),
        ("z", 2 * group),
        ("z", 2 * group + 1),
    )
)
OUT_WEIGHT_IDS = tuple(("out", -1, tile) for tile in range(32))
WEIGHT_IDS = INPUT_WEIGHT_IDS + OUT_WEIGHT_IDS


def weight_id(op: dict[str, Any]) -> tuple[str, int, int] | None:
    kind = op["kind"]
    if kind == "input_projection":
        return op["projection"], op["group"], op["output_head"]
    if kind == "out_projection":
        return "out", -1, op["output_tile"]
    return None


def selected_weight_ids(cache_tiles: int, priority: str) -> tuple[tuple[str, int, int], ...]:
    if not 0 <= cache_tiles <= len(WEIGHT_IDS):
        raise ValueError("cache tiles must be in [0, 128]")
    if priority == "input_first":
        ordered = INPUT_WEIGHT_IDS + OUT_WEIGHT_IDS
    elif priority == "out_first":
        ordered = OUT_WEIGHT_IDS + INPUT_WEIGHT_IDS
    else:
        raise ValueError("priority must be input_first or out_first")
    return ordered[:cache_tiles]


def apply_static_weight_residency(
    source_ops: list[dict[str, Any]],
    cache_tiles: int,
    priority: str = "input_first",
    bank_start: int = 64,
) -> list[dict[str, Any]]:
    """Return a deep-copied P35 graph with static weight-cache metadata.

    A cached tile has eight banks.  Cold misses read and refill those banks;
    warm hits only read them and have no external transfer.  Uncached tiles
    retain P35's bank-48 streaming path.
    """
    selected = selected_weight_ids(cache_tiles, priority)
    cache_index = {item: index for index, item in enumerate(selected)}
    ops = deepcopy(source_ops)
    for op in ops:
        identity = weight_id(op)
        if identity not in cache_index:
            continue
        index = cache_index[identity]
        first_bank = bank_start + index * CACHE_TILE_BANKS
        banks = list(range(first_bank, first_bank + CACHE_TILE_BANKS))
        hit = op["macroblock"] > 0
        op["weight_cache_id"] = identity
        op["weight_cache_hit"] = hit
        op["weight_cache_banks"] = banks
        op["weight_refill"] = not hit
        op["external_transfer_kib"] = 0 if hit else INPUT_WEIGHT_KIB
        if op["kind"] == "input_projection":
            op["extra_port_traffic"] = [
                traffic
                for traffic in op["extra_port_traffic"]
                if traffic["reason"] != "weight_port"
            ]
            for bank in banks:
                op["extra_port_traffic"].append(
                    {
                        "bank": bank,
                        "read_kib": CACHE_BANK_KIB,
                        "write_kib": 0 if hit else CACHE_BANK_KIB,
                        "reason": "weight_cache_port",
                    }
                )
    return ops


def external_traffic_kib(ops: list[dict[str, Any]]) -> dict[str, int]:
    """Measure external reads from the actual event metadata."""
    weight = sum(
        op.get("external_transfer_kib", 0)
        for op in ops
        if op["kind"] != "x_load"
    )
    x = sum(
        op.get("external_transfer_kib", 0)
        for op in ops
        if op["kind"] == "x_load"
    )
    hits = sum(bool(op.get("weight_cache_hit", False)) for op in ops)
    cold = sum(
        "weight_cache_id" in op and not op["weight_cache_hit"]
        for op in ops
    )
    return {
        "weight": weight,
        "x_load": x,
        "total": weight + x,
        "cache_hits": hits,
        "cache_cold_misses": cold,
    }


def cache_physical_layout(
    group_buffers: int,
    cache_tiles: int,
) -> dict[str, Any]:
    if group_buffers not in {1, 2}:
        raise ValueError("group buffers must be one or two")
    selected_weight_ids(cache_tiles, "input_first")
    base_banks = 64 if group_buffers == 1 else 66
    cache_banks = cache_tiles * CACHE_TILE_BANKS
    return {
        "input_group_buffers": group_buffers,
        "cache_tiles": cache_tiles,
        "base_banks": base_banks,
        "weight_cache_banks": cache_banks,
        "weight_cache_capacity_kib": cache_tiles * CACHE_TILE_KIB,
        "total_banks": base_banks + cache_banks,
        "total_capacity_kib": (base_banks + cache_banks) * CACHE_BANK_KIB,
    }


def broadcast_traffic_kib(
    per_core_traffic: dict[str, int],
    p_cores: int = 8,
) -> dict[str, Any]:
    """Compare unicast with synchronized weight broadcast.

    All P cores execute the same layer and weight schedule on different batches.
    Broadcast reads each non-resident weight once from DRAM but still delivers a
    full copy to every core's NoC leaf.  X activations are batch-private and are
    never broadcast.  NoC fabric routes, multicast fanout and contention are not
    represented by this traffic account.
    """
    if p_cores < 1:
        raise ValueError("P core count must be positive")
    weight = per_core_traffic["weight"]
    x = per_core_traffic["x_load"]
    unicast = p_cores * (weight + x)
    broadcast = weight + p_cores * x
    return {
        "p_cores": p_cores,
        "unicast_dram": unicast,
        "broadcast_dram": broadcast,
        "broadcast_dram_saved": unicast - broadcast,
        "broadcast_dram_reduction_ratio": unicast / broadcast,
        "unicast_noc_leaf": unicast,
        "broadcast_noc_leaf": unicast,
        "broadcast_weight_dram": weight,
        "private_x_dram": p_cores * x,
    }
