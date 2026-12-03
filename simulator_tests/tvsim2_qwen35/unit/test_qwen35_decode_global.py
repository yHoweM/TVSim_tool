from __future__ import annotations

from collections import Counter, deque
from functools import lru_cache

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    GDN_STATE_TRANSFER_KIB,
    build_qwen35_decode_graph,
    decode_macs_per_core,
    independent_decode_macs_per_core,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import traffic_contract

KIB = 1024
MIB = KIB * KIB


@lru_cache(maxsize=1)
def graph():
    return build_qwen35_decode_graph(batch=8, history_tokens=1024)


def test_p40_graph_is_acyclic_and_has_all_decode_operators() -> None:
    ops = graph()
    counts = Counter(op["kind"] for op in ops)
    assert len(ops) == 25824
    assert counts["decode_linear"] == 24 * 129 + 8 * 112 + 32 * 224 == 11160
    assert counts["gdn_state_read"] == counts["gdn_state_store"] == 24
    assert counts["kv_read"] == 8 * 4 * 8 == 256
    assert counts["kv_store"] == 8
    assert counts["decode_gqa_qk"] == counts["decode_gqa_softmax"] == 8 * 16 * 9
    assert counts["decode_gqa_pv"] == 2 * 8 * 16 * 9
    assert counts["decode_gdn_kv_mem"] == counts["decode_gdn_state_update"] == 24 * 32
    assert counts["decode_gdn_y"] == 24 * 32
    assert counts["x_load"] == counts["x_store"] == 32
    assert counts["decode_lm_barrier"] == counts["lm_head_gather"] == 1
    assert counts["lm_head"] == counts["lm_head_consume"] == 243

    indegree = [len(op["deps"]) for op in ops]
    queue = deque(index for index, degree in enumerate(indegree) if degree == 0)
    visited = 0
    while queue:
        op_id = queue.popleft()
        visited += 1
        for succ in ops[op_id]["succs"]:
            indegree[succ] -= 1
            if indegree[succ] == 0:
                queue.append(succ)
    assert visited == len(ops)


def test_p40_graph_macs_equal_independent_closed_form_exactly() -> None:
    measured = decode_macs_per_core(graph())
    expected = independent_decode_macs_per_core(batch=8, history_tokens=1024)
    assert expected["gdn_linear_per_layer"] == 218365952
    assert expected["gdn_recurrent_per_layer"] == 32 * 3 * 128 * 128
    assert expected["gqa_linear_per_layer"] == 209715200
    assert expected["gqa_attention_per_layer"] == 16 * 2 * 1025 * 256
    for key in ("body", "lm_head_padded", "total_padded"):
        assert measured[key] == expected[key]
    assert measured["body"] == 7023427584
    assert measured["lm_head_padded"] == 1019215872
    assert expected["lm_head_logical_all_cores"] == 8 * 4096 * 248320


def test_p40_external_bytes_include_state_history_kv_and_append() -> None:
    contract = traffic_contract(graph())
    assert contract == {
        "body_weight_kib": 6598 * 1024,
        "lm_head_weight_kib": 121.5 * 1024,
        "activation_read_kib": 160,
        "gdn_state_read_kib": 24 * GDN_STATE_TRANSFER_KIB,
        "gqa_kv_read_kib": 16 * 1024,
        "checkpoint_write_kib": 128,
        "gqa_kv_append_kib": 16,
        "gdn_state_write_kib": 24 * GDN_STATE_TRANSFER_KIB,
        "noc_leaf_per_core_kib": 6996912,
    }
    assert contract["gqa_kv_read_kib"] * KIB == 8 * 1024 * 2048
    assert contract["gqa_kv_append_kib"] * KIB == 8 * 2048


def test_p40_body_is_m1_but_gathered_lm_head_is_m8() -> None:
    ops = graph()
    body_linear = [op for op in ops if op["kind"] == "decode_linear"]
    assert {op["gemm_m"] for op in body_linear} == {1}
    qkv = next(op for op in body_linear if op["projection"] == "gdn_qkv")
    down = next(op for op in body_linear if op["projection"] == "ffn_down")
    assert (qkv["gemm_m"], qkv["gemm_n"], qkv["gemm_k"]) == (1, 128, 4096)
    assert (down["gemm_m"], down["gemm_n"], down["gemm_k"]) == (1, 128, 12288)
    assert qkv["duration"] == 4096 + 1 + 128 - 2
    assert down["duration"] == 12288 + 1 + 128 - 2
    assert all(op["gemm_m"] == 8 for op in ops if op["kind"] == "lm_head")


def test_p40_gqa_double_buffer_and_current_append_dependencies() -> None:
    by_name = {op["name"]: op for op in graph()}
    load2 = by_name["L3_KVRead_g0_t2"]
    for head in range(4):
        assert by_name[f"L3_PV_h{head}_t0_n1"]["id"] in load2["deps"]
        assert by_name[f"L3_PV_h{head}_t1_n1"]["id"] not in load2["deps"]
    current = by_name["L3_QK_h0_t8_current"]
    assert by_name["L3_KVAppend"]["id"] in current["deps"]
    assert current["gemm_n"] == 1
    assert by_name["L3_QK_h0_t7"]["id"] not in current["deps"]
    historical_bank = by_name["L3_KVRead_g0_t0"]["extra_port_traffic"][0]["bank"]
    current_bank = current["extra_port_traffic"][0]["bank"]
    assert historical_bank == 8
    assert current_bank == 16
    assert current_bank != historical_bank


def test_p40_gdn_recurrent_state_order_and_writeback() -> None:
    by_name = {op["name"]: op for op in graph()}
    decay = by_name["L0_StateDecay_h0"]
    kv_mem = by_name["L0_KVMem_h0"]
    delta = by_name["L0_Delta_h0"]
    update = by_name["L0_StateUpdate_h0"]
    y = by_name["L0_Y_h0"]
    assert decay["id"] in kv_mem["deps"]
    assert kv_mem["id"] in delta["deps"]
    assert delta["id"] in update["deps"]
    assert update["id"] in y["deps"]
    store = by_name["L0_StateStore"]
    assert all(by_name[f"L0_StateUpdate_h{head}"]["id"] in store["deps"] for head in range(32))
    assert store["external_transfer_kib"] == GDN_STATE_TRANSFER_KIB


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_p40_active_batch_scaling_covers_full_vocabulary(batch: int) -> None:
    ops = build_qwen35_decode_graph(batch=batch, history_tokens=1024)
    gather = next(op for op in ops if op["kind"] == "lm_head_gather")
    lm_head = [op for op in ops if op["kind"] == "lm_head"]
    expected_tiles = {1: 1940, 2: 970, 4: 485, 8: 243}[batch]
    assert gather["external_transfer_kib"] == 4 * batch
    assert len(lm_head) == expected_tiles
    assert batch * len(lm_head) >= 1940
    assert batch * len(lm_head) - 1940 < batch
    assert all(op["gemm_m"] == batch for op in lm_head)
    assert all(op["physical_vocab_tiles"] == batch * expected_tiles for op in lm_head)
    assert all(op["gemm_m"] == 1 for op in ops if op["kind"] == "decode_linear")
    measured = decode_macs_per_core(ops)
    expected = independent_decode_macs_per_core(batch, 1024)
    assert measured["body"] == expected["body"] == 7023427584
    assert measured["total_padded"] == expected["total_padded"]


def test_p40_single_core_event_replay_and_traffic_audit() -> None:
    ops = build_qwen35_decode_graph(batch=1, history_tokens=1024)
    result = schedule_global_gdn(
        ops,
        core_count=1,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
    )
    assert result["makespan_cycles_per_gdn_layer"] == 66763953
    assert result["operation_count"] == 29218
    assert result["shared_weight_operations"] == 11160
    assert result["dram_weight_bytes"] == (6598 + 970) * MIB
    assert result["dram_state_read_bytes"] == 24 * 2072 * KIB
    assert result["dram_kv_read_bytes"] == 16 * MIB
    assert result["aggregate_dram_gbps"] == 64
    assert result["dram_total_bytes"] == result["noc_leaf_bytes"] == 7865748 * KIB



def test_p40_nonaligned_history_kv_tail_has_exact_bytes_and_macs() -> None:
    ops = build_qwen35_decode_graph(batch=8, history_tokens=1279)
    group0_loads = [
        op for op in ops
        if op["kind"] == "kv_read" and op["name"].startswith("L3_KVRead_g0_")
    ]
    assert [op["kv_tokens"] for op in group0_loads] == [128] * 9 + [127]
    assert group0_loads[-1]["external_transfer_kib"] == 63.5
    contract = traffic_contract(ops)
    assert contract["gqa_kv_read_kib"] == 8 * 1279 * 2048 / 1024 == 20464
    assert decode_macs_per_core(ops)["body"] == independent_decode_macs_per_core(8, 1279)["body"]
