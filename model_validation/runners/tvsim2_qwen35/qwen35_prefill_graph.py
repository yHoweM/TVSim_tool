"""Qwen3.5-9B full-Prefill graph for the global multi-core scheduler.

GDN uses the P35 fine-grained graph.  Full-GQA and FFN use explicit tile/head
macro events with local port traffic.  Every layer has eight 128-token
macroblocks and an FFN after its token mixer.  X checkpoints, GDN state and GQA
KV handoff writes are explicit external operations.  The LM Head uses N-axis
partitioning across the configured core count (8P by default for P38) and is
deliberately not weight-broadcast.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from math import ceil
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_input_path import build_gdn_input_projection_graph

MACROBLOCKS = 8
BODY_LAYERS = 32
GDN_LAYERS = 24
GQA_LAYERS = 8
FFN_H_TILES = 96
FFN_OUT_TILES = 32
GQA_GROUPS = 4
GQA_HEADS = 16
LM_HEAD_LOGICAL_TILES = 1940
LM_HEAD_PHYSICAL_TILES = 1944  # 243 per core; 248,832 padded vocabulary columns
LM_HEAD_TILES_PER_CORE = 243
X_KIB = 512
KV_STORE_KIB = 256
GDN_STATE_STORE_KIB = 2048 + 24


def sa_cycles(k: int, m: int = 128, n: int = 128) -> int:
    return k + m + n - 2


def vector_cycles(elements: int) -> int:
    return ceil(elements / 512) + 2


def sfu_cycles(elements: int) -> int:
    return ceil(elements / 512) + 5


def online_softmax_cycles() -> int:
    return (
        2 * vector_cycles(128 * 128)
        + sfu_cycles(128 * 128)
        + vector_cycles(128 * 128)
        + sfu_cycles(128)
        + vector_cycles(128 * 128)
        + vector_cycles(128 * 256)
    )


class GraphBuilder:
    def __init__(self) -> None:
        self.ops: list[dict[str, Any]] = []

    def add(
        self,
        name: str,
        engine: str,
        duration: int,
        kind: str,
        deps: set[int] | tuple[int, ...] = (),
        **metadata: Any,
    ) -> int:
        op_id = len(self.ops)
        dependencies = set(deps)
        self.ops.append(
            {
                "id": op_id,
                "name": name,
                "engine": engine,
                "duration": max(1, duration),
                "kind": kind,
                "deps": dependencies,
                "succs": [],
                "external": True,
                **metadata,
            }
        )
        for dep in dependencies:
            self.ops[dep]["succs"].append(op_id)
        return op_id

    def add_dependency(self, op_id: int, dependency: int) -> None:
        if dependency not in self.ops[op_id]["deps"]:
            self.ops[op_id]["deps"].add(dependency)
            self.ops[dependency]["succs"].append(op_id)

    def extend(self, source: list[dict[str, Any]], prefix: str) -> dict[str, int]:
        mapping: dict[int, int] = {}
        named: dict[str, int] = {}
        for source_op in source:
            op_id = len(self.ops)
            mapping[source_op["id"]] = op_id
            op = deepcopy(source_op)
            op["id"] = op_id
            op["name"] = prefix + source_op["name"]
            op["deps"] = set()
            op["succs"] = []
            self.ops.append(op)
            named[source_op["name"]] = op_id
        for source_op in source:
            new_id = mapping[source_op["id"]]
            self.ops[new_id]["deps"] = {mapping[dep] for dep in source_op["deps"]}
            for dep in self.ops[new_id]["deps"]:
                self.ops[dep]["succs"].append(new_id)
        return named


def add_port(op: dict[str, Any], bank: int, read: int, write: int, reason: str) -> None:
    op.setdefault("extra_port_traffic", []).append(
        {"bank": bank, "read_kib": read, "write_kib": write, "reason": reason}
    )


def add_x_load(builder: GraphBuilder, name: str, deps: set[int] | tuple[int, ...] = ()) -> int:
    op_id = builder.add(
        name,
        "dma",
        1,
        "x_load",
        set(deps),
        external_transfer_kib=X_KIB,
        external_direction="read",
    )
    for bank in range(32, 40):
        add_port(builder.ops[op_id], bank, 0, 64, "x_port")
    return op_id


def add_ffn(
    builder: GraphBuilder,
    prefix: str,
    attention_done: set[int],
    mode: str,
) -> tuple[int, dict[str, int]]:
    """Add one full-H or streamed-Downacc FFN and its X checkpoint store."""
    if mode not in {"full_h", "stream_downacc"}:
        raise ValueError("FFN mode must be full_h or stream_downacc")
    weight_bank = 64 if mode == "full_h" else 48
    control_bank = 65 if mode == "full_h" else 56
    h_tile_bank = 57
    h_ids: list[int] = []
    gate_up_ids: list[int] = []
    for tile in range(FFN_H_TILES):
        pair = []
        for projection in ("Gate", "Up"):
            op_id = builder.add(
                f"{prefix}_{projection}{tile}",
                "sa",
                sa_cycles(4096),
                "ffn_gate_up",
                attention_done,
                macroblock=int(prefix.split("_m")[-1].split("_")[0]),
                external_transfer_kib=512,
                external_direction="read",
                weight_k_dim=4096,
                ffn_mode=mode,
            )
            add_port(builder.ops[op_id], weight_bank, 512, 512, "weight_port")
            for bank in range(32, 40):
                add_port(builder.ops[op_id], bank, 64, 0, "x_port")
            add_port(builder.ops[op_id], control_bank, 0, 16, "ffn_control_port")
            pair.append(op_id)
            gate_up_ids.append(op_id)
        h_bank = 40 + tile // 4 if mode == "full_h" else h_tile_bank
        h_id = builder.add(
            f"{prefix}_H{tile}",
            "vec",
            sfu_cycles(128 * 128) + vector_cycles(128 * 128),
            "ffn_h",
            set(pair),
            ffn_mode=mode,
        )
        add_port(builder.ops[h_id], control_bank, 32, 0, "ffn_control_port")
        add_port(builder.ops[h_id], h_bank, 0, 16, "ffn_h_port")
        h_ids.append(h_id)

    down_ids: list[int] = []
    if mode == "full_h":
        all_h = set(h_ids)
        for output_tile in range(FFN_OUT_TILES):
            down = builder.add(
                f"{prefix}_Down{output_tile}",
                "sa",
                sa_cycles(12288),
                "ffn_down",
                all_h,
                external_transfer_kib=1536,
                external_direction="read",
                weight_k_dim=12288,
                ffn_mode=mode,
            )
            add_port(builder.ops[down], weight_bank, 1536, 1536, "weight_port")
            for bank in range(40, 64):
                add_port(builder.ops[down], bank, 64, 0, "ffn_h_port")
            add_port(builder.ops[down], 66, 0, 16, "ffn_control_port")
            down_ids.append(down)
    else:
        previous_by_output: dict[int, int] = {}
        for h_tile in range(FFN_H_TILES):
            for output_tile in range(FFN_OUT_TILES):
                deps = {h_ids[h_tile]}
                if output_tile in previous_by_output:
                    deps.add(previous_by_output[output_tile])
                down = builder.add(
                    f"{prefix}_Down_h{h_tile}_n{output_tile}",
                    "sa",
                    sa_cycles(128),
                    "ffn_down",
                    deps,
                    external_transfer_kib=16,
                    external_direction="read",
                    weight_k_dim=128,
                    ffn_mode=mode,
                )
                add_port(builder.ops[down], weight_bank, 16, 16, "weight_port")
                add_port(builder.ops[down], h_tile_bank, 16, 0, "ffn_h_port")
                add_port(builder.ops[down], 40 + output_tile // 2, 32, 32, "ffn_downacc_port")
                previous_by_output[output_tile] = down
                if h_tile == FFN_H_TILES - 1:
                    down_ids.append(down)

    residual_ids: list[int] = []
    for output_tile, down in enumerate(down_ids):
        residual = builder.add(
            f"{prefix}_Residual{output_tile}",
            "vec",
            2 * vector_cycles(128 * 128) - 4,
            "ffn_residual",
            {down},
        )
        add_port(builder.ops[residual], 32 + output_tile // 4, 16, 16, "x_port")
        if mode == "full_h":
            add_port(builder.ops[residual], 66, 16, 0, "ffn_control_port")
        else:
            add_port(builder.ops[residual], 40 + output_tile // 2, 32, 0, "ffn_downacc_port")
        residual_ids.append(residual)
    store = builder.add(
        f"{prefix}_XStore",
        "dma",
        1,
        "x_store",
        set(residual_ids),
        external_transfer_kib=X_KIB,
        external_direction="write",
    )
    for bank in range(32, 40):
        add_port(builder.ops[store], bank, 64, 0, "x_port")
    return store, {
        "gate_up_count": len(gate_up_ids),
        "h_count": len(h_ids),
        "down_sa_count": FFN_OUT_TILES if mode == "full_h" else FFN_H_TILES * FFN_OUT_TILES,
        "residual_count": len(residual_ids),
    }


def add_gqa_attention_layer(
    builder: GraphBuilder,
    layer: int,
) -> dict[str, Any]:
    prefix = f"L{layer}_"
    x_loads: list[int] = []
    terminals: list[set[int]] = []
    projections: dict[tuple[str, int, int, int], int] = {}
    for macroblock in range(MACROBLOCKS):
        x_load = add_x_load(builder, f"{prefix}XLoad_m{macroblock}")
        x_loads.append(x_load)
        kv_projection_ids: list[int] = []
        contexts: list[int] = []
        previous_q_context: int | None = None
        for group in range(GQA_GROUPS):
            for projection in ("K", "V"):
                for n_tile in range(2):
                    op_id = builder.add(
                        f"{prefix}M{macroblock}_{projection}_g{group}_n{n_tile}",
                        "sa",
                        sa_cycles(4096),
                        "gqa_projection",
                        {x_load},
                        macroblock=macroblock,
                        external_transfer_kib=512,
                        external_direction="read",
                        weight_k_dim=4096,
                    )
                    add_port(builder.ops[op_id], 48, 512, 512, "weight_port")
                    for bank in range(32, 40):
                        add_port(builder.ops[op_id], bank, 64, 0, "x_port")
                    add_port(builder.ops[op_id], group * 8 + macroblock, 0, 16, "gqa_kv_port")
                    projections[(projection, group, n_tile, macroblock)] = op_id
                    kv_projection_ids.append(op_id)
            for q_head in range(4 * group, 4 * group + 4):
                deps = {x_load}
                if previous_q_context is not None:
                    deps.add(previous_q_context)
                for projection in ("Q", "Gate"):
                    for n_tile in range(2):
                        op_id = builder.add(
                            f"{prefix}M{macroblock}_{projection}_h{q_head}_n{n_tile}",
                            "sa",
                            sa_cycles(4096),
                            "gqa_projection",
                            deps,
                            macroblock=macroblock,
                            external_transfer_kib=512,
                            external_direction="read",
                            weight_k_dim=4096,
                        )
                        add_port(builder.ops[op_id], 48, 512, 512, "weight_port")
                        for bank in range(32, 40):
                            add_port(builder.ops[op_id], bank, 64, 0, "x_port")
                        add_port(builder.ops[op_id], 51, 0, 16, "gqa_q_port")
                        projections[(projection, q_head, n_tile, macroblock)] = op_id
                previous_pv: int | None = None
                for visible in range(macroblock + 1):
                    qk_deps = {
                        projections[("Q", q_head, 0, macroblock)],
                        projections[("Q", q_head, 1, macroblock)],
                        projections[("K", group, 0, visible)],
                        projections[("K", group, 1, visible)],
                    }
                    if previous_pv is not None:
                        qk_deps.add(previous_pv)
                    qk = builder.add(
                        f"{prefix}M{macroblock}_QK_h{q_head}_kv{visible}",
                        "sa",
                        sa_cycles(256),
                        "gqa_qk",
                        qk_deps,
                    )
                    add_port(builder.ops[qk], 51, 64, 32, "gqa_attention_port")
                    softmax = builder.add(
                        f"{prefix}M{macroblock}_Softmax_h{q_head}_kv{visible}",
                        "vec",
                        online_softmax_cycles(),
                        "gqa_softmax",
                        {qk},
                    )
                    add_port(builder.ops[softmax], 51, 32, 32, "gqa_attention_port")
                    pv_ids = []
                    for n_tile in range(2):
                        pv = builder.add(
                            f"{prefix}M{macroblock}_PV_h{q_head}_kv{visible}_n{n_tile}",
                            "sa",
                            sa_cycles(128),
                            "gqa_pv",
                            {
                                softmax,
                                projections[("V", group, n_tile, visible)],
                            },
                        )
                        add_port(builder.ops[pv], 52, 48, 32, "gqa_attention_port")
                        pv_ids.append(pv)
                    previous_pv = pv_ids[-1]
                context = builder.add(
                    f"{prefix}M{macroblock}_Context_h{q_head}",
                    "vec",
                    sfu_cycles(128 * 256) + vector_cycles(128 * 256),
                    "gqa_context",
                    {
                        previous_pv,
                        projections[("Gate", q_head, 0, macroblock)],
                        projections[("Gate", q_head, 1, macroblock)],
                    },
                )
                add_port(builder.ops[context], 51, 64, 0, "gqa_q_port")
                add_port(builder.ops[context], 40 + q_head // 2, 0, 32, "gqa_context_port")
                contexts.append(context)
                previous_q_context = context
        kv_store = builder.add(
            f"{prefix}M{macroblock}_KVStore",
            "dma",
            1,
            "kv_store",
            set(kv_projection_ids),
            external_transfer_kib=KV_STORE_KIB,
            external_direction="write",
        )
        for bank in range(8):
            add_port(builder.ops[kv_store], bank, 32, 0, "gqa_kv_port")
        residual_ids: list[int] = []
        for output_tile in range(32):
            projection = builder.add(
                f"{prefix}M{macroblock}_OProj_n{output_tile}",
                "sa",
                sa_cycles(4096),
                "gqa_projection",
                set(contexts),
                macroblock=macroblock,
                external_transfer_kib=512,
                external_direction="read",
                weight_k_dim=4096,
            )
            add_port(builder.ops[projection], 48, 512, 512, "weight_port")
            for bank in range(40, 48):
                add_port(builder.ops[projection], bank, 64, 0, "gqa_context_port")
            add_port(builder.ops[projection], 63, 0, 16, "out_staging_port")
            residual = builder.add(
                f"{prefix}M{macroblock}_OResidual_n{output_tile}",
                "vec",
                2 * vector_cycles(128 * 128) - 4,
                "gqa_residual",
                {projection},
            )
            add_port(builder.ops[residual], 32 + output_tile // 4, 16, 16, "x_port")
            add_port(builder.ops[residual], 63, 16, 0, "out_staging_port")
            residual_ids.append(residual)
        terminals.append(set(residual_ids))
    return {"x_loads": x_loads, "attention_done": terminals}


@lru_cache(maxsize=8)
def _gdn_source(vector_lanes: int, group_buffers: int) -> list[dict[str, Any]]:
    return build_gdn_input_projection_graph(vector_lanes, group_buffers=group_buffers)


def build_qwen35_prefill_graph(
    vector_lanes: int = 256,
    group_buffers: int = 1,
    ffn_mode: str = "full_h",
    lm_head_core_count: int = 8,
    lm_head_active_batch: int = 8,
) -> list[dict[str, Any]]:
    """Build 24 GDN + 8 Full-GQA layers, FFN, checkpoints and LM Head.

    The default LM Head contract reproduces P38's 8P mapping.  Other P-core
    counts must explicitly partition the logical vocabulary and set the gathered
    batch, rather than replicating only one 8P LM-head slice per core.
    """
    if lm_head_core_count not in {1, 2, 4, 8}:
        raise ValueError("LM-head core count must be 1, 2, 4 or 8")
    if lm_head_active_batch != lm_head_core_count:
        raise ValueError("current microbatch mapping requires LM-head batch to equal P-core count")
    lm_head_tiles = ceil(LM_HEAD_LOGICAL_TILES / lm_head_core_count)
    lm_head_gather_kib = 4 * lm_head_active_batch
    builder = GraphBuilder()
    previous_layer_store: int | None = None
    layer_terminals: list[int] = []
    ffn_counts = {"full_h": 0, "stream_downacc": 0}
    for layer in range(BODY_LAYERS):
        layer_kind = "gqa" if layer % 4 == 3 else "gdn"
        if layer_kind == "gdn":
            named = builder.extend(_gdn_source(vector_lanes, group_buffers), f"L{layer}_")
            x_loads = [named[f"XLoad_m{m}"] for m in range(MACROBLOCKS)]
            attention_done = [
                {named[f"OutResidual_m{m}_n{n}"] for n in range(32)}
                for m in range(MACROBLOCKS)
            ]
            final_states = {
                named[f"StateEpilogue_h{head}_c15"]
                for head in range(32)
            }
            state_store = builder.add(
                f"L{layer}_GDNStateStore",
                "dma",
                1,
                "gdn_state_store",
                final_states,
                external_transfer_kib=GDN_STATE_STORE_KIB,
                external_direction="write",
            )
            for bank in range(32):
                add_port(builder.ops[state_store], bank, 64, 0, "state_port")
            add_port(builder.ops[state_store], 48, 24, 0, "state_port")
        else:
            gqa = add_gqa_attention_layer(builder, layer)
            x_loads = gqa["x_loads"]
            attention_done = gqa["attention_done"]
        if previous_layer_store is not None:
            builder.add_dependency(x_loads[0], previous_layer_store)
        for macroblock in range(MACROBLOCKS):
            store, counts = add_ffn(
                builder,
                f"L{layer}_FFN_m{macroblock}",
                attention_done[macroblock],
                ffn_mode,
            )
            ffn_counts[ffn_mode] += 1
            if macroblock + 1 < MACROBLOCKS:
                builder.add_dependency(x_loads[macroblock + 1], store)
            previous_layer_store = store
        layer_terminals.append(previous_layer_store)

    # All cores must reach the body boundary before gathering final hidden.
    barrier = builder.add(
        "PrefillLMHeadBarrier",
        "sa",
        1,
        "prefill_lm_barrier",
        {previous_layer_store},
    )
    gather = builder.add(
        "LMHeadGather",
        "dma",
        1,
        "lm_head_gather",
        {barrier},
        external_transfer_kib=lm_head_gather_kib,
        external_direction="read",
    )
    add_port(builder.ops[gather], 32, 0, lm_head_gather_kib, "x_port")
    consume_ids: list[int] = []
    for tile in range(lm_head_tiles):
        deps = {gather}
        if tile >= 2:
            deps.add(consume_ids[tile - 2])
        projection = builder.add(
            f"LMHead_n{tile}",
            "sa",
            sa_cycles(4096, m=lm_head_active_batch),
            "lm_head",
            deps,
            external_transfer_kib=512,
            external_direction="read",
            weight_k_dim=4096,
            gemm_m=lm_head_active_batch,
            gemm_n=128,
            gemm_k=4096,
            logical_vocab_tiles=LM_HEAD_LOGICAL_TILES,
            physical_vocab_tiles=lm_head_core_count * lm_head_tiles,
        )
        add_port(builder.ops[projection], 48, 512, 512, "weight_port")
        add_port(builder.ops[projection], 32, lm_head_gather_kib, 0, "x_port")
        add_port(builder.ops[projection], 63, 0, lm_head_active_batch / 4, "lm_head_port")
        consume = builder.add(
            f"LMHeadConsume_n{tile}",
            "vec",
            vector_cycles(lm_head_active_batch * 128),
            "lm_head_consume",
            {projection},
        )
        add_port(builder.ops[consume], 63, lm_head_active_batch / 4, 0, "lm_head_port")
        consume_ids.append(consume)
    return builder.ops


def prefill_physical_capacity_kib(group_buffers: int, ffn_mode: str) -> dict[str, Any]:
    if group_buffers not in {1, 2}:
        raise ValueError("group buffers must be one or two")
    base_banks = 64 if group_buffers == 1 else 66
    banks = max(base_banks, 67) if ffn_mode == "full_h" else base_banks
    return {
        "group_buffers": group_buffers,
        "ffn_mode": ffn_mode,
        "banks": banks,
        "capacity_kib": banks * 64,
        "capacity_mib": banks * 64 / 1024,
        "full_h_live_set_kib": 2048 + 2240 if ffn_mode == "full_h" else None,
        "stream_downacc_live_set_kib": 2048 + 1744 if ffn_mode == "stream_downacc" else None,
    }
