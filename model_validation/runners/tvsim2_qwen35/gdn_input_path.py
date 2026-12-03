"""Qwen3.5 GDN input-projection and DRAM/NoC streaming events (P35).

The graph extends P34 rather than replacing its scheduler.  Each 128-token
macroblock has one packed b/a projection and sixteen head groups.  Each group
runs Q, K, V0, V1, Z0 and Z1 projections.  One or two 96-KiB Q/K/V/Z group
buffers can be selected; buffer reuse is expressed as event dependencies.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_output_path import (
    MACROBLOCKS,
    OUT_TILES_PER_MACROBLOCK,
    OUT_PROJECTION_CYCLES,
    WEIGHT_READ_KIB_PER_OUT_TILE,
    X_BANK_BASE,
    build_gdn_output_projection_graph,
    fixed_pool_layout,
)

KEY_GROUPS = 16
VALUE_HEADS = 32
CHUNKS_PER_MACROBLOCK = 2
INPUT_PROJECTION_CYCLES = 4096 + 128 + 128 - 2
BA_PROJECTION_CYCLES = 4096 + 128 + 64 - 2
INPUT_WEIGHT_KIB = 512
BA_WEIGHT_KIB = 256
BA_OUTPUT_KIB = 8
X_MACROBLOCK_KIB = 512
GROUP_OUTPUT_KIB = 96
WEIGHT_BANK = 48


def input_projection_address(projection: str, head: int, slot: int) -> dict[str, int]:
    """Address a full 128-token FP8 output tile in a Q/K/V/Z group slot."""
    if projection not in {"q", "k", "v", "z"}:
        raise ValueError("projection must be q, k, v, or z")
    if slot not in {0, 1}:
        raise ValueError("group slot must be zero or one")
    if projection in {"v", "z"}:
        if not 0 <= head < VALUE_HEADS:
            raise ValueError("V/Z head must be in [0, 32)")
        index = head % 2
    else:
        index = 0
    if projection == "q":
        bank, offset = 49, 0
    elif projection == "k":
        bank, offset = 49, 16
    elif projection == "v":
        bank, offset = 49, 32 + 16 * index
    else:
        bank, offset = 50, 16 * index
    if slot == 1:
        bank += 15
    return {"bank": bank, "offset_kib": offset, "size_kib": 16}


def _add_port(
    op: dict[str, Any],
    bank: int,
    read_kib: int,
    write_kib: int,
    reason: str,
) -> None:
    op.setdefault("extra_port_traffic", []).append(
        {
            "bank": bank,
            "read_kib": read_kib,
            "write_kib": write_kib,
            "reason": reason,
        }
    )


def _add_dependency(ops: list[dict[str, Any]], op_id: int, dependency: int) -> None:
    if dependency not in ops[op_id]["deps"]:
        ops[op_id]["deps"].add(dependency)
        ops[dependency]["succs"].append(op_id)


def build_gdn_input_projection_graph(
    vector_lanes: int,
    row_latency: int = 2,
    group_buffers: int = 1,
) -> list[dict[str, Any]]:
    """Build P34 plus input projections, X loads and external weight streams.

    A group slot is released only after both value heads in both c=64 chunks
    have completed OutputAdd.  This conservatively retains Z through gating and
    Q/K/V through all consumers.  With two slots, group g+2 waits for group g;
    with one slot every next group waits for the previous group.
    """
    if group_buffers not in {1, 2}:
        raise ValueError("group buffers must be one or two")
    ops = build_gdn_output_projection_graph(vector_lanes, row_latency)
    by_name = {op["name"]: op["id"] for op in ops}

    def add(
        name: str,
        engine: str,
        duration: int,
        kind: str,
        deps: set[int],
        **metadata: Any,
    ) -> int:
        op_id = len(ops)
        ops.append(
            {
                "id": op_id,
                "name": name,
                "engine": engine,
                "duration": max(1, duration),
                "kind": kind,
                "deps": set(deps),
                "succs": [],
                "external": True,
                **metadata,
            }
        )
        for dep in deps:
            ops[dep]["succs"].append(op_id)
        return op_id

    for macroblock in range(MACROBLOCKS):
        x_deps: set[int] = set()
        if macroblock > 0:
            x_deps = {
                by_name[f"OutResidual_m{macroblock - 1}_n{tile}"]
                for tile in range(OUT_TILES_PER_MACROBLOCK)
            }
        x_load = add(
            f"XLoad_m{macroblock}",
            "dma",
            1,
            "x_load",
            x_deps,
            macroblock=macroblock,
            external_transfer_kib=X_MACROBLOCK_KIB,
        )
        for bank in range(X_BANK_BASE, X_BANK_BASE + 8):
            _add_port(ops[x_load], bank, 0, X_MACROBLOCK_KIB // 8, "x_port")

        ba = add(
            f"BAProj_m{macroblock}",
            "sa",
            BA_PROJECTION_CYCLES,
            "ba_projection",
            {x_load},
            macroblock=macroblock,
            external_transfer_kib=BA_WEIGHT_KIB,
        )
        # Packed b/a[128,64] reads X and streams 256 KiB of weights.  Its 8-KiB
        # output shares bank 48 with the weight-slice stream.
        _add_port(ops[ba], WEIGHT_BANK, BA_WEIGHT_KIB, BA_WEIGHT_KIB + BA_OUTPUT_KIB, "weight_port")
        for bank in range(X_BANK_BASE, X_BANK_BASE + 8):
            _add_port(ops[ba], bank, X_MACROBLOCK_KIB // 8, 0, "x_port")

        for group in range(KEY_GROUPS):
            projection_ids: dict[tuple[str, int], int] = {}
            reuse_deps: set[int] = set()
            if group >= group_buffers:
                previous = group - group_buffers
                for head in (2 * previous, 2 * previous + 1):
                    for chunk in (2 * macroblock, 2 * macroblock + 1):
                        reuse_deps.add(by_name[f"OutputAdd_h{head}_c{chunk}"])
            for projection, head in (
                ("q", group),
                ("k", group),
                ("v", 2 * group),
                ("v", 2 * group + 1),
                ("z", 2 * group),
                ("z", 2 * group + 1),
            ):
                label = projection.upper() + (str(head) if projection in {"v", "z"} else "")
                name = f"InProj_m{macroblock}_g{group}_{label}"
                slot = group % group_buffers
                op_id = add(
                    name,
                    "sa",
                    INPUT_PROJECTION_CYCLES,
                    "input_projection",
                    {x_load} | reuse_deps,
                    macroblock=macroblock,
                    group=group,
                    group_slot=slot,
                    projection=projection,
                    output_head=head,
                    external_transfer_kib=INPUT_WEIGHT_KIB,
                )
                projection_ids[(projection, head)] = op_id
                _add_port(
                    ops[op_id],
                    WEIGHT_BANK,
                    INPUT_WEIGHT_KIB,
                    INPUT_WEIGHT_KIB,
                    "weight_port",
                )
                for bank in range(X_BANK_BASE, X_BANK_BASE + 8):
                    _add_port(ops[op_id], bank, X_MACROBLOCK_KIB // 8, 0, "x_port")
                address = input_projection_address(projection, head, slot)
                _add_port(ops[op_id], address["bank"], 0, 16, "input_group_port")

            for chunk in (2 * macroblock, 2 * macroblock + 1):
                q = projection_ids[("q", group)]
                k = projection_ids[("k", group)]
                qk = by_name[f"QK_g{group}_c{chunk}"]
                _add_dependency(ops, qk, q)
                _add_dependency(ops, qk, k)
                q_address = input_projection_address("q", group, group % group_buffers)
                k_address = input_projection_address("k", group, group % group_buffers)
                _add_port(ops[qk], q_address["bank"], 8, 0, "input_group_port")
                _add_port(ops[qk], k_address["bank"], 8, 0, "input_group_port")

                for head in (2 * group, 2 * group + 1):
                    v = projection_ids[("v", head)]
                    z = projection_ids[("z", head)]
                    kv_scale = by_name[f"KVscale_h{head}_c{chunk}"]
                    qd_kd = by_name[f"QdKd_h{head}_c{chunk}"]
                    a_decay = by_name[f"Adecay_h{head}_c{chunk}"]
                    output_add = by_name[f"OutputAdd_h{head}_c{chunk}"]
                    for op_id in (kv_scale, qd_kd, a_decay):
                        _add_dependency(ops, op_id, ba)
                    _add_dependency(ops, kv_scale, v)
                    _add_dependency(ops, qd_kd, q)
                    _add_dependency(ops, qd_kd, k)
                    _add_dependency(ops, output_add, z)

                    v_address = input_projection_address("v", head, group % group_buffers)
                    z_address = input_projection_address("z", head, group % group_buffers)
                    _add_port(ops[kv_scale], v_address["bank"], 8, 0, "input_group_port")
                    _add_port(ops[qd_kd], q_address["bank"], 8, 0, "input_group_port")
                    _add_port(ops[qd_kd], k_address["bank"], 8, 0, "input_group_port")
                    _add_port(ops[output_add], z_address["bank"], 8, 0, "input_group_port")

    # P34 already models local Out-weight reads.  P35 adds the simultaneous
    # refill write and external DRAM/NoC/DMA stream to the same operation.
    for op in ops:
        if op["kind"] == "out_projection":
            op["weight_refill"] = True
            op["external_transfer_kib"] = WEIGHT_READ_KIB_PER_OUT_TILE
    return ops


def input_projection_pool_layout(group_buffers: int = 1) -> dict[str, Any]:
    """Physical bank account for one or two input-group buffers."""
    if group_buffers not in {1, 2}:
        raise ValueError("group buffers must be one or two")
    layout = deepcopy(fixed_pool_layout(6))
    layout["input_group_buffers"] = group_buffers
    layout["input_group_logical_kib"] = group_buffers * GROUP_OUTPUT_KIB
    if group_buffers == 2:
        layout["components"].append(
            {
                "name": "second_input_group",
                "bank_start": 64,
                "banks": 2,
                "reserved_kib": GROUP_OUTPUT_KIB,
                "capacity_kib": 128,
                "organization": "Q/K/V pair in bank 64; Z pair in bank 65; 32 KiB fragmented",
            }
        )
        layout["bank_count"] = 66
        layout["reserved_kib"] += GROUP_OUTPUT_KIB
    layout["total_capacity_kib"] = layout["bank_count"] * 64
    layout["sp4_physical_feasible"] = layout["bank_count"] <= 64
    layout["whole_bank_headroom_kib"] = max(0, 64 - layout["bank_count"]) * 64
    return layout


def input_projection_traffic_kib() -> dict[str, int]:
    """Conservative per-P-core, per-GDN-layer external read traffic."""
    qkvz = MACROBLOCKS * KEY_GROUPS * 6 * INPUT_WEIGHT_KIB
    ba = MACROBLOCKS * BA_WEIGHT_KIB
    out = MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * WEIGHT_READ_KIB_PER_OUT_TILE
    x = MACROBLOCKS * X_MACROBLOCK_KIB
    return {
        "qkvz_weight": qkvz,
        "ba_weight": ba,
        "out_weight": out,
        "x_load": x,
        "weight_total": qkvz + ba + out,
        "dram_noc_total": qkvz + ba + out + x,
    }


def old_serialized_gdn_cycles_per_layer() -> dict[str, int]:
    """P24 components replaced by the P35 unified graph."""
    recurrent = MACROBLOCKS * VALUE_HEADS * CHUNKS_PER_MACROBLOCK * 1716
    inputs = MACROBLOCKS * (
        KEY_GROUPS * 6 * INPUT_PROJECTION_CYCLES + BA_PROJECTION_CYCLES
    )
    out = MACROBLOCKS * OUT_TILES_PER_MACROBLOCK * OUT_PROJECTION_CYCLES
    return {"recurrent": recurrent, "input_projection": inputs, "out_projection": out}
