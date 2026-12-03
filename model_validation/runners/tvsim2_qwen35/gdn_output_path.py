"""GDN Yg collection and output-projection events with a fixed SRAM map."""
from __future__ import annotations

from math import ceil
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule import (
    build_recurrence_graph,
)

VALUE_HEADS = 32
CHUNKS = 16
MACROBLOCKS = 8
OUT_TILES_PER_MACROBLOCK = 32
OUT_PROJECTION_CYCLES = 4096 + 128 + 128 - 2
YG_CHUNK_KIB = 8
OUT_TILE_KIB = 16
YG_READ_KIB_PER_OUT_TILE = 512
WEIGHT_READ_KIB_PER_OUT_TILE = 512

STATE_BANK_BASE = 0
X_BANK_BASE = 32
YG_BANK_BASE = 40
WEIGHT_CONTROL_BANK_BASE = 48
JOB_QK_BANK_BASE = 51
QK_USED_KIB = 32
OUT_STAGING_OFFSET_KIB = 32


def fused_yg_gate_cycles(vector_lanes: int) -> int:
    """Serialized RMSNorm/SiLU(Z)/gate/convert proxy on the vector resource.

    Six full 64x128 vector passes are combined with two full SFU passes and
    one 64-element row-rsqrt pass. Each SFU pass adds four cycles of latency.
    This is an explicit macro proxy, not a validated production-kernel schedule.
    """
    if vector_lanes < 1:
        raise ValueError("vector lanes must be positive")
    vector = ceil(64 * 128 / vector_lanes)
    return 8 * vector + ceil(64 / vector_lanes) + 12


def output_residual_cycles(vector_lanes: int) -> int:
    """BF16 residual addition plus FP8 conversion for one 128x128 tile."""
    if vector_lanes < 1:
        raise ValueError("vector lanes must be positive")
    return 2 * ceil(128 * 128 / vector_lanes)


def yg_address(head: int, chunk: int) -> dict[str, int]:
    if not 0 <= head < VALUE_HEADS:
        raise ValueError("Yg head must be in [0, 32)")
    if not 0 <= chunk < CHUNKS:
        raise ValueError("Yg chunk must be in [0, 16)")
    return {
        "bank": YG_BANK_BASE + head // 4,
        "offset_kib": 16 * (head % 4) + YG_CHUNK_KIB * (chunk % 2),
        "size_kib": YG_CHUNK_KIB,
    }


def x_output_address(output_tile: int) -> dict[str, int]:
    if not 0 <= output_tile < OUT_TILES_PER_MACROBLOCK:
        raise ValueError("output tile must be in [0, 32)")
    return {
        "bank": X_BANK_BASE + output_tile // 4,
        "offset_kib": 16 * (output_tile % 4),
        "size_kib": OUT_TILE_KIB,
    }


def qk_bank(job_bank_count: int) -> int:
    if job_bank_count < 1:
        raise ValueError("job bank count must be positive")
    return JOB_QK_BANK_BASE + 2 * job_bank_count


def out_staging_address(output_tile: int, job_bank_count: int = 6) -> dict[str, int]:
    if not 0 <= output_tile < OUT_TILES_PER_MACROBLOCK:
        raise ValueError("output tile must be in [0, 32)")
    return {
        "bank": qk_bank(job_bank_count),
        "offset_kib": OUT_STAGING_OFFSET_KIB + OUT_TILE_KIB * (output_tile % 2),
        "size_kib": OUT_TILE_KIB,
    }


def fixed_pool_layout(job_bank_count: int = 6) -> dict[str, Any]:
    """Static bank map with Out staging overlaid on the QK bank's free half."""
    shared_bank = qk_bank(job_bank_count)
    components = [
        {
            "name": "persistent_state",
            "bank_start": 0,
            "banks": 32,
            "reserved_kib": 2048,
            "organization": "one 64-KiB bank per value head",
        },
        {
            "name": "x_macroblock",
            "bank_start": 32,
            "banks": 8,
            "reserved_kib": 512,
            "organization": "four 16-KiB output-channel tiles per bank",
        },
        {
            "name": "yg_macroblock",
            "bank_start": 40,
            "banks": 8,
            "reserved_kib": 512,
            "organization": "four heads per bank; two 8-KiB FP8 chunks per 16-KiB head slice",
        },
        {
            "name": "weight_and_control",
            "bank_start": 48,
            "banks": 3,
            "reserved_kib": 192,
            "organization": "2x16-KiB weight slices + 96-KiB Q/K/V/Z + 8-KiB b/a + 56-KiB conv",
        },
        {
            "name": "job_private_scratch",
            "bank_start": 51,
            "banks": 2 * job_bank_count,
            "reserved_kib": 2 * job_bank_count * 64,
            "organization": f"two jobs x {job_bank_count} private 64-KiB banks",
        },
        {
            "name": "qk_and_out_staging",
            "bank_start": shared_bank,
            "banks": 1,
            "reserved_kib": 64,
            "organization": "two 16-KiB QK tiles at 0/16 KiB; two Out tiles at 32/48 KiB",
        },
    ]
    bank_count = shared_bank + 1
    if bank_count < 64:
        components.append(
            {
                "name": "unallocated",
                "bank_start": bank_count,
                "banks": 64 - bank_count,
                "reserved_kib": 0,
                "organization": "whole-bank headroom; feasibility still requires event replay",
            }
        )
    for component in components:
        component["capacity_kib"] = component["banks"] * 64
    return {
        "bank_kib": 64,
        "bank_count": bank_count,
        "reserved_kib": sum(item["reserved_kib"] for item in components),
        "whole_bank_headroom_kib": max(0, 64 - bank_count) * 64,
        "job_bank_count_per_job": job_bank_count,
        "components": components,
    }


def build_gdn_output_projection_graph(
    vector_lanes: int,
    row_latency: int = 2,
) -> list[dict[str, Any]]:
    """Extend the P33 DAG with fused Yg stores and per-macroblock Out tiles.

    A single 512-KiB Yg buffer is reused across macroblocks. Therefore every
    Yg-producing output_add in macroblock m>0 waits for the last Out projection
    of macroblock m-1. Two Out staging slots allow one residual to overlap the
    next projection while preventing slot overwrite.
    """
    ops = build_recurrence_graph(vector_lanes, row_latency)
    output_adds: dict[tuple[int, int], int] = {}
    for op in ops:
        if op["kind"] != "output_add":
            continue
        suffix = op["name"].rsplit("_h", 1)[1]
        head_text, chunk_text = suffix.split("_c")
        head, chunk = int(head_text), int(chunk_text)
        op["duration"] += fused_yg_gate_cycles(vector_lanes)
        op["fused_yg_gate"] = True
        op["macroblock"] = chunk // 2
        output_adds[(head, chunk)] = op["id"]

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

    previous_last_projection: int | None = None
    for macroblock in range(MACROBLOCKS):
        macro_outputs = {
            output_adds[(head, chunk)]
            for chunk in (2 * macroblock, 2 * macroblock + 1)
            for head in range(VALUE_HEADS)
        }
        if previous_last_projection is not None:
            for output_add in macro_outputs:
                ops[output_add]["deps"].add(previous_last_projection)
                ops[previous_last_projection]["succs"].append(output_add)

        residual_ids: list[int] = []
        for output_tile in range(OUT_TILES_PER_MACROBLOCK):
            deps = set(macro_outputs)
            if output_tile >= 2:
                deps.add(residual_ids[output_tile - 2])
            projection = add(
                f"OutProj_m{macroblock}_n{output_tile}",
                "sa",
                OUT_PROJECTION_CYCLES,
                "out_projection",
                deps,
                macroblock=macroblock,
                output_tile=output_tile,
            )
            residual = add(
                f"OutResidual_m{macroblock}_n{output_tile}",
                "vec",
                output_residual_cycles(vector_lanes),
                "out_residual",
                {projection},
                macroblock=macroblock,
                output_tile=output_tile,
            )
            residual_ids.append(residual)
        previous_last_projection = residual_ids[-1] - 1

    return ops
