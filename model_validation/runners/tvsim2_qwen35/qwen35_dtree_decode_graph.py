"""Single-D-core, all-batch Qwen3.5 Decode graph with 64-lane trees (P43).

Linear projections are shared across all batches so each FP8 weight is fetched
once.  Attention, vector work, GDN state and GQA KV remain per-batch operations.
State and historical-KV buffers acquire explicit inter-batch lifetime deps, so
weight reuse does not implicitly require B copies of the persistent state/KV
working buffers.  The existing event scheduler is reused with one active core.
"""
from __future__ import annotations

from copy import deepcopy
from math import ceil
import re
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    BODY_LAYERS,
    GQA_HEAD_DIM,
    HIDDEN,
    LM_HEAD_LOGICAL_TILES,
    build_qwen35_decode_graph,
    decode_softmax_cycles,
    independent_decode_macs_per_core,
)

SHARED_KINDS = {
    "decode_linear",
    "lm_head",
    "lm_head_consume",
    "decode_lm_barrier",
    "lm_head_gather",
}
TREE_LANES = 64
# ASAP7 bf16_dtree64: one registered multiply stage + six registered add levels.
TREE_PIPELINE_CYCLES = 7


def dtree_gemv_cycles(n: int, k: int, batch: int, trees: int) -> int:
    """N/T groups of K/64 dots for each batch, II=1 plus pipeline latency."""
    return ceil(n / trees) * ceil(k / TREE_LANES) * batch + TREE_PIPELINE_CYCLES


def _add_dependency(ops: list[dict[str, Any]], op_id: int, dependency: int) -> None:
    if dependency not in ops[op_id]["deps"]:
        ops[op_id]["deps"].add(dependency)
        ops[dependency]["succs"].append(op_id)


def build_dtree_decode_graph(
    batch: int = 8,
    history_tokens: int = 1024,
    trees: int = 16,
) -> list[dict[str, Any]]:
    if batch not in {1, 2, 4, 8, 16, 32}:
        raise ValueError("batch must be a power of two between 1 and 32")
    if trees not in {1, 2, 4, 8, 16, 32, 64}:
        raise ValueError("trees must be a power of two between 1 and 64")
    source = build_qwen35_decode_graph(
        batch=batch,
        history_tokens=history_tokens,
        lm_tile_count=LM_HEAD_LOGICAL_TILES,
    )
    ops: list[dict[str, Any]] = []
    mapping: dict[tuple[int, int | None], int] = {}
    instances: dict[int, list[int | None]] = {}

    for op in source:
        batches = [None] if op["kind"] in SHARED_KINDS else list(range(batch))
        instances[op["id"]] = batches
        for batch_index in batches:
            new_op = deepcopy(op)
            new_op["id"] = len(ops)
            new_op["name"] = op["name"] if batch_index is None else f"{op['name']}_b{batch_index}"
            new_op["deps"] = set()
            new_op["succs"] = []
            new_op["dtree_batch_index"] = batch_index
            new_op["dtree_trees"] = trees
            mapping[(op["id"], batch_index)] = new_op["id"]
            ops.append(new_op)

    for op in source:
        for batch_index in instances[op["id"]]:
            new_id = mapping[(op["id"], batch_index)]
            new_op = ops[new_id]
            for dep in op["deps"]:
                dep_op = source[dep]
                if op["kind"] in SHARED_KINDS and dep_op["kind"] not in SHARED_KINDS:
                    new_op["deps"].update(mapping[(dep, b)] for b in range(batch))
                elif dep_op["kind"] in SHARED_KINDS:
                    new_op["deps"].add(mapping[(dep, None)])
                else:
                    new_op["deps"].add(mapping[(dep, batch_index)])
            for dep in new_op["deps"]:
                ops[dep]["succs"].append(new_id)

            kind = op["kind"]
            if kind == "decode_linear":
                new_op["mac_count"] = op["mac_count"] * batch
                new_op["gemm_m"] = batch
                new_op["duration"] = dtree_gemv_cycles(op["gemm_n"], op["gemm_k"], batch, trees)
                new_op["weight_consumer_bytes_per_cycle"] = TREE_LANES * trees / batch
                scaled_ports = []
                for traffic in op.get("extra_port_traffic", []):
                    scaled = deepcopy(traffic)
                    if traffic["reason"] != "weight_port":
                        scaled["read_kib"] *= batch
                        scaled["write_kib"] *= batch
                    scaled_ports.append(scaled)
                new_op["extra_port_traffic"] = scaled_ports
            elif kind == "lm_head":
                new_op["duration"] = dtree_gemv_cycles(op["gemm_n"], op["gemm_k"], batch, trees)
                new_op["weight_consumer_bytes_per_cycle"] = TREE_LANES * trees / batch
            elif new_op["engine"] == "sa" and kind not in SHARED_KINDS:
                if kind == "decode_gdn_state_update":
                    # Short-K outer products are packed across tree lanes.
                    new_op["duration"] = ceil(op["mac_count"] / (TREE_LANES * trees)) + TREE_PIPELINE_CYCLES
                else:
                    new_op["duration"] = dtree_gemv_cycles(op["gemm_n"], op["gemm_k"], 1, trees)

    by_name = {op["name"]: op["id"] for op in ops}
    # One recurrent-state working set is reused across batches within each layer.
    for layer in range(BODY_LAYERS):
        if layer % 4 == 3:
            continue
        for batch_index in range(1, batch):
            load = by_name[f"L{layer}_StateLoad_b{batch_index}"]
            previous_store = by_name[f"L{layer}_StateStore_b{batch_index - 1}"]
            _add_dependency(ops, load, previous_store)

    # Historical double buffers and current-K/V banks cannot be overwritten by
    # batch b until batch b-1 has consumed the corresponding KV group.
    for layer in range(3, BODY_LAYERS, 4):
        for group in range(4):
            for batch_index in range(1, batch):
                # Heads 4g..4g+3 belong to this KV group.
                previous_consumers = [
                    op["id"] for op in ops
                    if op["kind"] == "decode_gqa_pv"
                    and op["name"].startswith(f"L{layer}_PV_h")
                    and op["name"].endswith(f"_b{batch_index - 1}")
                    and 4 * group <= int(op["name"].split("_h")[1].split("_")[0]) < 4 * group + 4
                ]
                assert len(previous_consumers) == 4 * 2 * (ceil(history_tokens / 128) + 1)
                for tile in range(min(2, ceil(history_tokens / 128))):
                    load = by_name[f"L{layer}_KVRead_g{group}_t{tile}_b{batch_index}"]
                    for consumer in previous_consumers:
                        _add_dependency(ops, load, consumer)
    return ops


def _resize_partial_tile(op: dict[str, Any], tokens: int, trees: int) -> None:
    kind = op["kind"]
    if kind == "kv_read":
        op["kv_tokens"] = tokens
        op["external_transfer_kib"] = 2 * tokens * GQA_HEAD_DIM / 1024
        for traffic in op.get("extra_port_traffic", []):
            if traffic["reason"] == "gqa_kv_port":
                traffic["write_kib"] = 2 * tokens * GQA_HEAD_DIM / 1024
    elif kind == "decode_gqa_qk":
        op["mac_count"] = tokens * op["gemm_k"]
        op["gemm_n"] = tokens
        op["duration"] = dtree_gemv_cycles(op["gemm_n"], op["gemm_k"], 1, trees)
        for traffic in op.get("extra_port_traffic", []):
            if traffic["reason"] == "gqa_k_port":
                traffic["read_kib"] = tokens * GQA_HEAD_DIM / 1024
            elif traffic["reason"] == "gqa_score_port":
                traffic["write_kib"] = tokens * 2 / 1024
    elif kind == "decode_gqa_softmax":
        op["duration"] = decode_softmax_cycles(tokens)
        for traffic in op.get("extra_port_traffic", []):
            if traffic["reason"] == "gqa_score_port":
                traffic["read_kib"] = tokens * 2 / 1024
                traffic["write_kib"] = tokens / 1024
    elif kind == "decode_gqa_pv":
        op["mac_count"] = tokens * op["gemm_n"]
        op["gemm_k"] = tokens
        op["duration"] = dtree_gemv_cycles(op["gemm_n"], op["gemm_k"], 1, trees)
        for traffic in op.get("extra_port_traffic", []):
            if traffic["reason"] == "gqa_v_port":
                traffic["read_kib"] = tokens * 128 / 1024
            elif traffic["reason"] == "gqa_context_port":
                traffic["read_kib"] = tokens / 1024
    else:
        raise ValueError(f"unsupported partial-tile operation: {kind}")


def build_variable_history_dtree_decode_graph(
    history_tokens: tuple[int, int] = (1024, 1152),
    trees: int = 16,
) -> list[dict[str, Any]]:
    """Build two B8 requests with request-private whole or partial GQA KV tiles."""
    if len(history_tokens) != 2 or any(history < 1 for history in history_tokens):
        raise ValueError("variable-history grouping requires two positive histories")
    batch_per_request = 8
    batch = 16
    maximum = max(history_tokens)
    source = build_dtree_decode_graph(batch=batch, history_tokens=maximum, trees=trees)
    removed: set[int] = set()
    for op in source:
        batch_index = op.get("dtree_batch_index")
        if batch_index is None:
            continue
        request_index = batch_index // batch_per_request
        history = history_tokens[request_index]
        op["dtree_request_index"] = request_index
        op["dtree_history_tokens"] = history
        tile_limit = ceil(history / 128)
        if op["kind"] == "kv_read":
            tile = op["kv_tile"]
            if tile >= tile_limit:
                removed.add(op["id"])
            elif tile == tile_limit - 1:
                tokens = history - tile * 128
                if op["kv_tokens"] != tokens:
                    _resize_partial_tile(op, tokens, trees)
        elif op["kind"] in {"decode_gqa_qk", "decode_gqa_softmax", "decode_gqa_pv"} and "_current" not in op["name"]:
            match = re.search(r"_t(\d+)(?:_|$)", op["name"])
            assert match is not None
            tile = int(match.group(1))
            if tile >= tile_limit:
                removed.add(op["id"])
            elif tile == tile_limit - 1:
                tokens = history - tile * 128
                old_tokens = op["gemm_n"] if op["kind"] == "decode_gqa_qk" else op.get("gemm_k")
                if op["kind"] == "decode_gqa_softmax" or old_tokens != tokens:
                    _resize_partial_tile(op, tokens, trees)
    kept = [op for op in source if op["id"] not in removed]
    by_name = {op["name"]: op["id"] for op in kept}
    for op in kept:
        op["deps"].difference_update(removed)
        if op["kind"] != "decode_gqa_qk" or "_current" not in op["name"]:
            continue
        history = op["dtree_history_tokens"]
        if history == maximum:
            continue
        layer = int(op["name"].split("_")[0][1:])
        head = int(re.search(r"_h(\d+)(?:_|$)", op["name"]).group(1))
        previous_name = f"L{layer}_PV_h{head}_t{ceil(history / 128) - 1}_n1_b{op['dtree_batch_index']}"
        op["deps"].add(by_name[previous_name])
    mapping = {op["id"]: index for index, op in enumerate(kept)}
    for op in kept:
        old_deps = set(op["deps"])
        op["id"] = mapping[op["id"]]
        op["deps"] = {mapping[dep] for dep in old_deps}
        op["succs"] = []
        op["dtree_request_histories"] = history_tokens
    for op in kept:
        for dep in op["deps"]:
            kept[dep]["succs"].append(op["id"])
    return kept


def independent_dtree_macs(batch: int, history_tokens: int) -> dict[str, int]:
    per_batch = independent_decode_macs_per_core(batch, history_tokens)
    body = per_batch["body"] * batch
    lm_head = batch * HIDDEN * 248320
    return {
        "body_per_batch": per_batch["body"],
        "body": body,
        "lm_head": lm_head,
        "total": body + lm_head,
        "lm_head_logical_tiles": LM_HEAD_LOGICAL_TILES,
        "lm_head_padding_tiles": 0,
    }
