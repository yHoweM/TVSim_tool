"""Multi-D-core N/head-partitioned Qwen3.5 Decode graphs (P44).

Every linear N tile still contains all batches and the full K dimension, so
weights are read once globally and no cross-core partial-sum reduction is
needed.  GDN/GQA recurrent work is partitioned by head.  GDN state transfers
are split by the same head ownership; the convolution history remains on D0.

``ideal_activation`` retains the P43 local-input dependency edges and adds no
interconnect traffic.  ``explicit_activation`` inserts one shared-store/NoC
input delivery per linear N tile.  The latter is an operation-level proxy, not
a finalized shared-SRAM organization.
"""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    GDN_CONV_HISTORY_KIB,
    GDN_HEADS,
    X_KIB,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import (
    build_dtree_decode_graph,
    build_variable_history_dtree_decode_graph,
)

HEAD_NAME = re.compile(r"_h(?P<head>\d+)(?:_|$)")
STATE_KINDS = {"gdn_state_read", "gdn_state_store"}
LINEAR_KINDS = {"decode_linear", "lm_head"}
ACTIVATION_KIND = "activation_tile_input"


def _head_index(op: dict[str, Any]) -> int | None:
    match = HEAD_NAME.search(op["name"])
    return int(match.group("head")) if match is not None else None


def _state_heads(core: int, core_count: int) -> list[int]:
    return list(range(core, GDN_HEADS, core_count))


def _split_state_op(op: dict[str, Any], core: int, core_count: int) -> dict[str, Any]:
    new_op = deepcopy(op)
    new_op["name"] = f"{op['name']}_d{core}"
    new_op["core"] = core
    new_op["dtree_state_heads"] = _state_heads(core, core_count)
    # Preserve the audited P40/P43 state-transfer contract: 64 KiB per head.
    # The recurrent MAC shape alone must not be used to infer persistent bytes.
    state_kib_per_head = (op["external_transfer_kib"] - GDN_CONV_HISTORY_KIB) / GDN_HEADS
    state_kib = len(new_op["dtree_state_heads"]) * state_kib_per_head
    conv_kib = GDN_CONV_HISTORY_KIB if core == 0 else 0
    new_op["external_transfer_kib"] = state_kib + conv_kib
    ports = []
    for traffic in op.get("extra_port_traffic", []):
        if traffic["reason"] == "state_port" and traffic["bank"] not in new_op["dtree_state_heads"]:
            continue
        if traffic["reason"] == "conv_history_port" and core != 0:
            continue
        ports.append(deepcopy(traffic))
    new_op["extra_port_traffic"] = ports
    return new_op


def build_dtree_partition_graph(
    batch: int = 8,
    history_tokens: int = 1024,
    trees_per_core: int = 16,
    core_count: int = 2,
    activation_model: str = "ideal",
    request_histories: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    if core_count not in {1, 2, 4, 8, 12, 16}:
        raise ValueError("D core count must be 1, 2, 4, 8, 12 or 16")
    if activation_model not in {"ideal", "explicit"}:
        raise ValueError("activation_model must be ideal or explicit")
    if request_histories is None:
        source = build_dtree_decode_graph(
            batch=batch,
            history_tokens=history_tokens,
            trees=trees_per_core,
        )
    else:
        if batch != 8 * len(request_histories):
            raise ValueError("variable-history batch must equal eight per request")
        source = build_variable_history_dtree_decode_graph(
            history_tokens=request_histories,
            trees=trees_per_core,
        )
    ops: list[dict[str, Any]] = []
    clones: dict[int, list[int]] = {}
    linear_cursor = 0

    for old in source:
        if old["kind"] in STATE_KINDS:
            ids = []
            for core in range(core_count):
                new_op = _split_state_op(old, core, core_count)
                new_op["id"] = len(ops)
                new_op["deps"] = set()
                new_op["succs"] = []
                ids.append(new_op["id"])
                ops.append(new_op)
            clones[old["id"]] = ids
            continue

        new_op = deepcopy(old)
        new_op["id"] = len(ops)
        new_op["deps"] = set()
        new_op["succs"] = []
        kind = old["kind"]
        head = _head_index(old)
        if kind in LINEAR_KINDS:
            core = linear_cursor % core_count
            linear_cursor += 1
            new_op["dtree_n_slice"] = (linear_cursor - 1) // core_count
        elif head is not None:
            core = head % core_count
        elif kind == "kv_read":
            core = old["kv_group"] % core_count
        elif kind in {"decode_ffn_h", "lm_head_consume"} or kind.endswith("_residual"):
            if kind == "decode_ffn_h":
                producer = next(dep for dep in old["deps"] if "_Gate" in source[dep]["name"])
            elif kind.endswith("_residual"):
                producer = next(dep for dep in old["deps"] if source[dep]["kind"] == "decode_linear")
            else:
                producer = next(iter(old["deps"]))
            core = ops[clones[producer][0]]["core"]
        else:
            # Layer checkpoints and full-width vector/normalization operations
            # form explicit synchronization points on D0.
            core = 0
        new_op["core"] = core
        clones[old["id"]] = [new_op["id"]]
        ops.append(new_op)

    for old in source:
        for new_id in clones[old["id"]]:
            new_op = ops[new_id]
            for dep in old["deps"]:
                dep_op = source[dep]
                dep_ids = clones[dep]
                if len(dep_ids) > 1:
                    if old["kind"] in STATE_KINDS and dep_op["kind"] in STATE_KINDS | {
                        "decode_gdn_state_update"
                    }:
                        dep_ids = [dep_ids[new_op["core"]]]
                    elif old["kind"] == "decode_gdn_conv":
                        dep_ids = [dep_ids[0]]
                    elif _head_index(old) is not None:
                        dep_ids = [dep_ids[new_op["core"]]]
                new_op["deps"].update(dep_ids)

    if activation_model == "explicit":
        _insert_activation_transfers(ops, batch)

    for op in ops:
        op["succs"] = []
    for op in ops:
        for dep in op["deps"]:
            ops[dep]["succs"].append(op["id"])
    return ops


def _insert_activation_transfers(ops: list[dict[str, Any]], batch: int) -> None:
    """Insert a full-B input delivery before every linear N tile.

    Ordinary X is 4 KiB/batch, FFN Down H is 12 KiB/batch.  The transfer writes
    the consumer's local input bank; the original compute-side SRAM read is
    retained.  LM-Head double-buffer dependencies move to the transfer, so the
    projection cannot start before its input delivery has completed.
    """
    linear_ids = [op["id"] for op in ops if op["kind"] in LINEAR_KINDS]
    for op_id in linear_ids:
        op = ops[op_id]
        input_kib = batch * (12 if op.get("projection") == "ffn_down" else X_KIB)
        input_bank = 40 if op.get("projection") == "ffn_down" else 32
        transfer = {
            "id": len(ops),
            "name": f"{op['name']}_ActivationIn",
            "engine": "dma",
            "duration": 1,
            "kind": ACTIVATION_KIND,
            "core": op["core"],
            "deps": set(op["deps"]),
            "succs": [],
            "activation_transfer_kib": input_kib,
            "activation_source": "shared_activation_store_proxy",
            "extra_port_traffic": [
                {
                    "bank": input_bank,
                    "read_kib": 0,
                    "write_kib": input_kib,
                    "reason": "activation_input_port",
                }
            ],
        }
        ops.append(transfer)
        op["deps"] = {transfer["id"]}
        op["activation_model"] = "explicit"
    for op in ops:
        if op["kind"] in LINEAR_KINDS and "activation_model" not in op:
            op["activation_model"] = "ideal"


def partition_traffic_contract(ops: list[dict[str, Any]]) -> dict[str, int]:
    by_kind: dict[str, int] = {}
    for op in ops:
        by_kind[op["kind"]] = by_kind.get(op["kind"], 0) + op.get("external_transfer_kib", 0)
    activation_kib = sum(op.get("activation_transfer_kib", 0) for op in ops)
    external_kib = sum(by_kind.values())
    return {
        "body_weight_kib": by_kind.get("decode_linear", 0),
        "lm_head_weight_kib": by_kind.get("lm_head", 0),
        "activation_read_kib": by_kind.get("x_load", 0) + by_kind.get("lm_head_gather", 0),
        "gdn_state_read_kib": by_kind.get("gdn_state_read", 0),
        "gqa_kv_read_kib": by_kind.get("kv_read", 0),
        "checkpoint_write_kib": by_kind.get("x_store", 0),
        "gqa_kv_append_kib": by_kind.get("kv_store", 0),
        "gdn_state_write_kib": by_kind.get("gdn_state_store", 0),
        "external_noc_leaf_kib": external_kib,
        "linear_activation_input_kib": activation_kib,
        "noc_leaf_total_kib": external_kib + activation_kib,
    }
