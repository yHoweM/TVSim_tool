"""Qwen3.5-9B single-token cached-Decode graph for the global scheduler (P40).

The body uses one batch per P core and M=1 systolic GEMV events.  GDN performs
an explicit recurrent state read/update/write; Full-GQA streams historical KV
in 128-token tiles through double buffers and appends the current K/V.  The LM
Head gathers all active batches and partitions vocabulary columns across cores,
so its M equals the active batch count rather than one.

External bytes and MAC counts are independent graph metadata.  Timing remains
an operation-level event model, not a production-kernel, command-level DRAM or
RTL implementation.
"""
from __future__ import annotations

from math import ceil
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import (
    GraphBuilder,
    add_port,
    sa_cycles,
    sfu_cycles,
    vector_cycles,
)

HIDDEN = 4096
BODY_LAYERS = 32
GDN_LAYERS = 24
GQA_LAYERS = 8
GDN_QKV = 8192
GDN_HEADS = 32
GDN_HEAD_DIM = 128
GDN_STATE_KIB = 2048
GDN_CONV_HISTORY_KIB = 24
GDN_STATE_TRANSFER_KIB = GDN_STATE_KIB + GDN_CONV_HISTORY_KIB
GQA_HEADS = 16
GQA_GROUPS = 4
GQA_HEAD_DIM = 256
FFN_INTERMEDIATE = 12288
FFN_H_TILES = FFN_INTERMEDIATE // 128
FFN_OUT_TILES = HIDDEN // 128
LM_HEAD_LOGICAL_TILES = 1940
X_KIB = HIDDEN // 1024
KV_APPEND_KIB = 2 * 4 * GQA_HEAD_DIM // 1024
SA_MACS_PER_CYCLE = 128 * 128


def lm_head_tiles_per_core(batch: int) -> int:
    """Cover the full logical vocabulary for every active core count."""
    return ceil(LM_HEAD_LOGICAL_TILES / batch)


def decode_softmax_cycles(tokens: int) -> int:
    """Online max/sub/exp/sum/reciprocal/convert/Oacc-rescale proxy."""
    return (
        2 * vector_cycles(tokens)
        + sfu_cycles(tokens)
        + vector_cycles(tokens)
        + sfu_cycles(1)
        + vector_cycles(tokens)
        + vector_cycles(GQA_HEAD_DIM)
    )


def _add_linear(
    builder: GraphBuilder,
    name: str,
    deps: set[int] | tuple[int, ...],
    *,
    k: int,
    n: int = 128,
    m: int = 1,
    projection: str,
    input_kib: float = X_KIB,
    input_bank: int = 32,
    output_bank: int = 63,
) -> int:
    """Add one streamed FP8 weight tile and its exact M/N/K contract."""
    weight_kib = k * n // 1024
    op_id = builder.add(
        name,
        "sa",
        sa_cycles(k, m=m, n=n),
        "decode_linear",
        deps,
        external_transfer_kib=weight_kib,
        external_direction="read",
        weight_k_dim=k,
        projection=projection,
        mac_count=m * n * k,
        gemm_m=m,
        gemm_n=n,
        gemm_k=k,
    )
    add_port(builder.ops[op_id], 48, weight_kib, weight_kib, "weight_port")
    add_port(builder.ops[op_id], input_bank, input_kib, 0, "gemv_input_port")
    add_port(builder.ops[op_id], output_bank, 0, m * n / 1024, "gemv_output_port")
    return op_id


def _add_x_load(builder: GraphBuilder, name: str, deps: set[int] | tuple[int, ...] = ()) -> int:
    op_id = builder.add(
        name,
        "dma",
        1,
        "x_load",
        deps,
        external_transfer_kib=X_KIB,
        external_direction="read",
    )
    add_port(builder.ops[op_id], 32, 0, X_KIB, "x_port")
    return op_id


def _add_residual(
    builder: GraphBuilder,
    name: str,
    projection: int,
    residual_source: int,
    kind: str,
) -> int:
    op_id = builder.add(
        name,
        "vec",
        vector_cycles(128),
        kind,
        {projection, residual_source},
    )
    add_port(builder.ops[op_id], 32, 0.125, 0.125, "x_port")
    add_port(builder.ops[op_id], 63, 0.125, 0, "out_staging_port")
    return op_id


def _add_ffn(
    builder: GraphBuilder,
    prefix: str,
    attention_residuals: list[int],
    x_load: int,
) -> int:
    gate_up: dict[int, list[int]] = {}
    h_ids: list[int] = []
    for tile in range(FFN_H_TILES):
        pair = [
            _add_linear(
                builder,
                f"{prefix}_{projection}{tile}",
                set(attention_residuals),
                k=HIDDEN,
                projection=f"ffn_{projection.lower()}",
            )
            for projection in ("Gate", "Up")
        ]
        gate_up[tile] = pair
        h_id = builder.add(
            f"{prefix}_H{tile}",
            "vec",
            sfu_cycles(128) + vector_cycles(128),
            "decode_ffn_h",
            set(pair),
        )
        add_port(builder.ops[h_id], 63, 0.25, 0, "ffn_control_port")
        add_port(builder.ops[h_id], 40 + tile // 4, 0, 0.125, "ffn_h_port")
        h_ids.append(h_id)

    residuals: list[int] = []
    all_h = set(h_ids)
    for output_tile in range(FFN_OUT_TILES):
        down = _add_linear(
            builder,
            f"{prefix}_Down{output_tile}",
            all_h,
            k=FFN_INTERMEDIATE,
            projection="ffn_down",
            input_kib=0,
            input_bank=40,
        )
        for h_bank in range(40, 64):
            add_port(builder.ops[down], h_bank, 0.5, 0, "ffn_h_port")
        residuals.append(
            _add_residual(
                builder,
                f"{prefix}_Residual{output_tile}",
                down,
                attention_residuals[output_tile],
                "decode_ffn_residual",
            )
        )
    store = builder.add(
        f"{prefix}_XStore",
        "dma",
        1,
        "x_store",
        set(residuals),
        external_transfer_kib=X_KIB,
        external_direction="write",
    )
    add_port(builder.ops[store], 32, X_KIB, 0, "x_port")
    return store


def _add_gdn_layer(builder: GraphBuilder, layer: int, previous_store: int | None) -> int:
    prefix = f"L{layer}_"
    x_load = _add_x_load(builder, f"{prefix}XLoad", () if previous_store is None else {previous_store})
    state_load = builder.add(
        f"{prefix}StateLoad",
        "dma",
        1,
        "gdn_state_read",
        {x_load},
        external_transfer_kib=GDN_STATE_TRANSFER_KIB,
        external_direction="read",
    )
    for bank in range(32):
        add_port(builder.ops[state_load], bank, 0, 64, "state_port")
    add_port(builder.ops[state_load], 32, 0, GDN_CONV_HISTORY_KIB, "conv_history_port")

    qkv = [
        _add_linear(
            builder,
            f"{prefix}QKV_n{tile}",
            {x_load},
            k=HIDDEN,
            projection="gdn_qkv",
            output_bank=51,
        )
        for tile in range(GDN_QKV // 128)
    ]
    z = [
        _add_linear(
            builder,
            f"{prefix}Z_n{tile}",
            {x_load},
            k=HIDDEN,
            projection="gdn_z",
            output_bank=51,
        )
        for tile in range(HIDDEN // 128)
    ]
    ba = _add_linear(
        builder,
        f"{prefix}BA",
        {x_load},
        k=HIDDEN,
        n=64,
        projection="gdn_ba",
    )
    conv = builder.add(
        f"{prefix}Conv",
        "vec",
        vector_cycles(4 * GDN_QKV) + sfu_cycles(GDN_QKV),
        "decode_gdn_conv",
        {state_load, *qkv},
    )
    add_port(builder.ops[conv], 51, GDN_QKV / 1024, GDN_QKV / 1024, "gdn_qkv_port")
    add_port(builder.ops[conv], 32, GDN_CONV_HISTORY_KIB, GDN_CONV_HISTORY_KIB, "conv_history_port")
    control = builder.add(
        f"{prefix}Control",
        "vec",
        2 * sfu_cycles(32) + vector_cycles(32),
        "decode_gdn_control",
        {ba},
    )
    add_port(builder.ops[control], 63, 64 / 1024, 64 / 1024, "gdn_control_port")
    qk_norm = builder.add(
        f"{prefix}QKNorm",
        "vec",
        2 * (vector_cycles(2048) + sfu_cycles(128)) + vector_cycles(2048),
        "decode_gdn_qk_norm",
        {conv},
    )
    add_port(builder.ops[qk_norm], 51, 4, 4, "gdn_qkv_port")

    state_updates: list[int] = []
    y_ids: list[int] = []
    for head in range(GDN_HEADS):
        decay = builder.add(
            f"{prefix}StateDecay_h{head}",
            "vec",
            vector_cycles(GDN_HEAD_DIM * GDN_HEAD_DIM) + sfu_cycles(1),
            "decode_gdn_state_decay",
            {state_load, control},
        )
        add_port(builder.ops[decay], head, 64, 64, "state_port")
        kv_mem = builder.add(
            f"{prefix}KVMem_h{head}",
            "sa",
            sa_cycles(GDN_HEAD_DIM, m=1, n=GDN_HEAD_DIM),
            "decode_gdn_kv_mem",
            {decay, qk_norm},
            mac_count=GDN_HEAD_DIM * GDN_HEAD_DIM,
            gemm_m=1,
            gemm_n=GDN_HEAD_DIM,
            gemm_k=GDN_HEAD_DIM,
        )
        add_port(builder.ops[kv_mem], head, 64, 0, "state_port")
        add_port(builder.ops[kv_mem], 51, 128 / 1024, 0.5, "gdn_recurrence_port")
        delta = builder.add(
            f"{prefix}Delta_h{head}",
            "vec",
            2 * vector_cycles(GDN_HEAD_DIM),
            "decode_gdn_delta",
            {kv_mem, conv, control},
        )
        add_port(builder.ops[delta], 51, 0.625, 0.5, "gdn_recurrence_port")
        update = builder.add(
            f"{prefix}StateUpdate_h{head}",
            "sa",
            sa_cycles(1, m=GDN_HEAD_DIM, n=GDN_HEAD_DIM),
            "decode_gdn_state_update",
            {delta},
            mac_count=GDN_HEAD_DIM * GDN_HEAD_DIM,
            gemm_m=GDN_HEAD_DIM,
            gemm_n=GDN_HEAD_DIM,
            gemm_k=1,
        )
        add_port(builder.ops[update], head, 64, 64, "state_port")
        add_port(builder.ops[update], 51, 0.625, 0, "gdn_recurrence_port")
        state_updates.append(update)
        y = builder.add(
            f"{prefix}Y_h{head}",
            "sa",
            sa_cycles(GDN_HEAD_DIM, m=1, n=GDN_HEAD_DIM),
            "decode_gdn_y",
            {update, qk_norm},
            mac_count=GDN_HEAD_DIM * GDN_HEAD_DIM,
            gemm_m=1,
            gemm_n=GDN_HEAD_DIM,
            gemm_k=GDN_HEAD_DIM,
        )
        add_port(builder.ops[y], head, 64, 0, "state_port")
        add_port(builder.ops[y], 51, 128 / 1024, 128 / 1024, "gdn_recurrence_port")
        y_ids.append(y)

    state_store = builder.add(
        f"{prefix}StateStore",
        "dma",
        1,
        "gdn_state_store",
        {state_load, conv, *state_updates},
        external_transfer_kib=GDN_STATE_TRANSFER_KIB,
        external_direction="write",
    )
    for bank in range(32):
        add_port(builder.ops[state_store], bank, 64, 0, "state_port")
    add_port(builder.ops[state_store], 32, GDN_CONV_HISTORY_KIB, 0, "conv_history_port")

    gated = builder.add(
        f"{prefix}GatedRMSNorm",
        "vec",
        sfu_cycles(HIDDEN) + 3 * vector_cycles(HIDDEN) + sfu_cycles(GDN_HEADS),
        "decode_gdn_gated_norm",
        {*y_ids, *z},
    )
    add_port(builder.ops[gated], 51, 8, 4, "gdn_yg_port")
    output_residuals: list[int] = []
    for tile in range(FFN_OUT_TILES):
        projection = _add_linear(
            builder,
            f"{prefix}Out_n{tile}",
            {gated},
            k=HIDDEN,
            projection="gdn_out",
            input_kib=X_KIB,
            input_bank=51,
        )
        output_residuals.append(
            _add_residual(builder, f"{prefix}OutResidual_n{tile}", projection, x_load, "decode_gdn_residual")
        )
    return _add_ffn(builder, f"{prefix}FFN", output_residuals, x_load)


def _add_gqa_layer(
    builder: GraphBuilder,
    layer: int,
    previous_store: int | None,
    history_tokens: int,
    kv_tile_tokens: int,
) -> int:
    prefix = f"L{layer}_"
    x_load = _add_x_load(builder, f"{prefix}XLoad", () if previous_store is None else {previous_store})
    projections: dict[str, Any] = {"Q": {}, "Gate": {}, "K": {}, "V": {}}
    all_q: list[int] = []
    all_k: list[int] = []
    all_v: list[int] = []
    for group in range(GQA_GROUPS):
        for projection in ("K", "V"):
            ids = [
                _add_linear(
                    builder,
                    f"{prefix}{projection}_g{group}_n{n_tile}",
                    {x_load},
                    k=HIDDEN,
                    projection=f"gqa_{projection.lower()}",
                    output_bank=16 + group,
                )
                for n_tile in range(2)
            ]
            projections[projection][group] = ids
            (all_k if projection == "K" else all_v).extend(ids)
        for head in range(4 * group, 4 * group + 4):
            for projection in ("Q", "Gate"):
                ids = [
                    _add_linear(
                        builder,
                        f"{prefix}{projection}_h{head}_n{n_tile}",
                        {x_load},
                        k=HIDDEN,
                        projection=f"gqa_{projection.lower()}",
                        output_bank=51,
                    )
                    for n_tile in range(2)
                ]
                projections[projection][head] = ids
                if projection == "Q":
                    all_q.extend(ids)

    norm = builder.add(
        f"{prefix}QKNormRoPE",
        "vec",
        2 * (vector_cycles(HIDDEN) + sfu_cycles(GQA_HEADS)) + vector_cycles(HIDDEN),
        "decode_gqa_qk_norm_rope",
        {*all_q, *all_k},
    )
    add_port(builder.ops[norm], 51, 4, 4, "gqa_q_port")
    for group in range(GQA_GROUPS):
        add_port(builder.ops[norm], 16 + group, 0.25, 0.25, "gqa_k_port")
    append = builder.add(
        f"{prefix}KVAppend",
        "dma",
        1,
        "kv_store",
        {norm, *all_v},
        external_transfer_kib=KV_APPEND_KIB,
        external_direction="write",
    )
    for group in range(GQA_GROUPS):
        add_port(builder.ops[append], 16 + group, 0.5, 0, "gqa_kv_port")

    previous_pv: dict[int, int] = {}
    previous_tile_pv: dict[tuple[int, int], list[int]] = {}
    history_tiles = ceil(history_tokens / kv_tile_tokens)

    def add_attention_tile(group: int, tile: int, tokens: int, current: bool) -> None:
        load: int | None = None
        kv_bank = 16 + group if current else 8 + 2 * group + tile % 2
        if not current:
            deps = {x_load}
            if tile >= 2:
                deps.update(previous_tile_pv[(group, tile - 2)])
            load = builder.add(
                f"{prefix}KVRead_g{group}_t{tile}",
                "dma",
                1,
                "kv_read",
                deps,
                external_transfer_kib=2 * tokens * GQA_HEAD_DIM / 1024,
                external_direction="read",
                kv_group=group,
                kv_tile=tile,
                kv_tokens=tokens,
            )
            add_port(builder.ops[load], kv_bank, 0, 2 * tokens * GQA_HEAD_DIM / 1024, "gqa_kv_port")
        tile_pv: list[int] = []
        for head in range(4 * group, 4 * group + 4):
            qk_deps = {norm, append} if current else {norm, load}
            if head in previous_pv:
                qk_deps.add(previous_pv[head])
            qk = builder.add(
                f"{prefix}QK_h{head}_t{tile}{'_current' if current else ''}",
                "sa",
                sa_cycles(GQA_HEAD_DIM, m=1, n=tokens),
                "decode_gqa_qk",
                qk_deps,
                mac_count=tokens * GQA_HEAD_DIM,
                gemm_m=1,
                gemm_n=tokens,
                gemm_k=GQA_HEAD_DIM,
            )
            add_port(builder.ops[qk], kv_bank, tokens * GQA_HEAD_DIM / 1024, 0, "gqa_k_port")
            add_port(builder.ops[qk], 51, GQA_HEAD_DIM / 1024, tokens * 2 / 1024, "gqa_score_port")
            softmax = builder.add(
                f"{prefix}Softmax_h{head}_t{tile}{'_current' if current else ''}",
                "vec",
                decode_softmax_cycles(tokens),
                "decode_gqa_softmax",
                {qk},
            )
            add_port(builder.ops[softmax], 51, tokens * 2 / 1024, tokens / 1024, "gqa_score_port")
            add_port(builder.ops[softmax], 52, 0.5, 0.5, "gqa_oacc_port")
            for n_tile in range(2):
                pv = builder.add(
                    f"{prefix}PV_h{head}_t{tile}_n{n_tile}{'_current' if current else ''}",
                    "sa",
                    sa_cycles(tokens, m=1, n=128),
                    "decode_gqa_pv",
                    {softmax, append} if current else {softmax, load},
                    mac_count=tokens * 128,
                    gemm_m=1,
                    gemm_n=128,
                    gemm_k=tokens,
                )
                add_port(builder.ops[pv], kv_bank, tokens * 128 / 1024, 0, "gqa_v_port")
                add_port(builder.ops[pv], 52, tokens / 1024, 0.25, "gqa_context_port")
                previous_pv[head] = pv
                if n_tile == 1:
                    tile_pv.append(pv)
        if not current:
            previous_tile_pv[(group, tile)] = tile_pv

    for group in range(GQA_GROUPS):
        for tile in range(history_tiles):
            tokens = min(kv_tile_tokens, history_tokens - tile * kv_tile_tokens)
            add_attention_tile(group, tile, tokens, current=False)
        add_attention_tile(group, history_tiles, 1, current=True)

    contexts = []
    for head in range(GQA_HEADS):
        context = builder.add(
            f"{prefix}Context_h{head}",
            "vec",
            sfu_cycles(GQA_HEAD_DIM) + vector_cycles(GQA_HEAD_DIM),
            "decode_gqa_context",
            {previous_pv[head], *projections["Gate"][head]},
        )
        add_port(builder.ops[context], 51, 0.5, 0, "gqa_gate_port")
        add_port(builder.ops[context], 52, 0.5, 0.25, "gqa_context_port")
        contexts.append(context)

    output_residuals: list[int] = []
    for tile in range(FFN_OUT_TILES):
        projection = _add_linear(
            builder,
            f"{prefix}Out_n{tile}",
            set(contexts),
            k=HIDDEN,
            projection="gqa_out",
            input_kib=X_KIB,
            input_bank=52,
        )
        output_residuals.append(
            _add_residual(builder, f"{prefix}OutResidual_n{tile}", projection, x_load, "decode_gqa_residual")
        )
    return _add_ffn(builder, f"{prefix}FFN", output_residuals, x_load)


def build_qwen35_decode_graph(
    batch: int = 8,
    history_tokens: int = 1024,
    kv_tile_tokens: int = 128,
    lm_tile_count: int | None = None,
) -> list[dict[str, Any]]:
    """Build a cached-Decode step, optionally overriding LM tiles per core."""
    if batch not in {1, 2, 4, 8, 16, 32}:
        raise ValueError("active batch/core count must be a power of two between 1 and 32")
    if history_tokens < 1 or kv_tile_tokens < 1:
        raise ValueError("history and KV tile lengths must be positive")
    builder = GraphBuilder()
    previous_store: int | None = None
    for layer in range(BODY_LAYERS):
        if layer % 4 == 3:
            previous_store = _add_gqa_layer(
                builder, layer, previous_store, history_tokens, kv_tile_tokens
            )
        else:
            previous_store = _add_gdn_layer(builder, layer, previous_store)

    barrier = builder.add(
        "DecodeLMHeadBarrier",
        "sa",
        1,
        "decode_lm_barrier",
        {previous_store},
    )
    gather = builder.add(
        "DecodeLMHeadGather",
        "dma",
        1,
        "lm_head_gather",
        {barrier},
        external_transfer_kib=batch * X_KIB,
        external_direction="read",
    )
    add_port(builder.ops[gather], 32, 0, batch * X_KIB, "x_port")
    consume_ids: list[int] = []
    lm_tiles = lm_head_tiles_per_core(batch) if lm_tile_count is None else lm_tile_count
    if lm_tiles < 1:
        raise ValueError("LM tile count must be positive")
    for tile in range(lm_tiles):
        deps = {gather}
        if tile >= 2:
            deps.add(consume_ids[tile - 2])
        projection = builder.add(
            f"DecodeLMHead_n{tile}",
            "sa",
            sa_cycles(HIDDEN, m=batch, n=128),
            "lm_head",
            deps,
            external_transfer_kib=HIDDEN * 128 // 1024,
            external_direction="read",
            weight_k_dim=HIDDEN,
            mac_count=batch * HIDDEN * 128,
            gemm_m=batch,
            gemm_n=128,
            gemm_k=HIDDEN,
            logical_vocab_tiles=LM_HEAD_LOGICAL_TILES,
            physical_vocab_tiles=(batch if lm_tile_count is None else 1) * lm_tiles,
        )
        add_port(builder.ops[projection], 48, 512, 512, "weight_port")
        add_port(builder.ops[projection], 32, batch * X_KIB, 0, "x_port")
        add_port(builder.ops[projection], 63, 0, batch * 128 * 2 / 1024, "lm_head_port")
        consume = builder.add(
            f"DecodeLMHeadConsume_n{tile}",
            "vec",
            vector_cycles(batch * 128),
            "lm_head_consume",
            {projection},
        )
        add_port(builder.ops[consume], 63, batch * 128 * 2 / 1024, 0, "lm_head_port")
        consume_ids.append(consume)
    return builder.ops


def decode_macs_per_core(ops: list[dict[str, Any]]) -> dict[str, int]:
    totals = {
        "gdn_linear": 0,
        "gdn_recurrent": 0,
        "gqa_linear": 0,
        "gqa_attention": 0,
        "lm_head_padded": 0,
    }
    for op in ops:
        count = op.get("mac_count", 0)
        kind = op["kind"]
        if kind == "decode_linear":
            projection = op["projection"]
            key = "gdn_linear" if projection.startswith("gdn_") else "gqa_linear"
            if projection.startswith("ffn_"):
                key = "gdn_linear" if int(op["name"].split("_")[0][1:]) % 4 != 3 else "gqa_linear"
            totals[key] += count
        elif kind in {"decode_gdn_kv_mem", "decode_gdn_state_update", "decode_gdn_y"}:
            totals["gdn_recurrent"] += count
        elif kind in {"decode_gqa_qk", "decode_gqa_pv"}:
            totals["gqa_attention"] += count
        elif kind == "lm_head":
            totals["lm_head_padded"] += count
    totals["body"] = sum(totals[key] for key in ("gdn_linear", "gdn_recurrent", "gqa_linear", "gqa_attention"))
    totals["total_padded"] = totals["body"] + totals["lm_head_padded"]
    return totals


def independent_decode_macs_per_core(batch: int, history_tokens: int) -> dict[str, int]:
    """Closed-form workload shapes, independent of graph construction."""
    ffn = 3 * HIDDEN * FFN_INTERMEDIATE
    gdn_linear = (
        HIDDEN * GDN_QKV
        + HIDDEN * HIDDEN
        + 2 * HIDDEN * 32
        + HIDDEN * HIDDEN
        + ffn
    )
    gdn_recurrent = GDN_HEADS * 3 * GDN_HEAD_DIM * GDN_HEAD_DIM
    gqa_linear = 2 * HIDDEN * HIDDEN + 2 * HIDDEN * 1024 + HIDDEN * HIDDEN + ffn
    gqa_attention = GQA_HEADS * 2 * (history_tokens + 1) * GQA_HEAD_DIM
    body = GDN_LAYERS * (gdn_linear + gdn_recurrent) + GQA_LAYERS * (gqa_linear + gqa_attention)
    lm_head_padded = batch * HIDDEN * lm_head_tiles_per_core(batch) * 128
    return {
        "gdn_linear_per_layer": gdn_linear,
        "gdn_recurrent_per_layer": gdn_recurrent,
        "gqa_linear_per_layer": gqa_linear,
        "gqa_attention_per_layer": gqa_attention,
        "body": body,
        "lm_head_padded": lm_head_padded,
        "total_padded": body + lm_head_padded,
        "lm_head_logical_all_cores": batch * HIDDEN * 248320,
    }
