from __future__ import annotations

from collections import Counter, deque
from functools import lru_cache

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import (
    WEIGHT_KINDS,
    schedule_global_gdn,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import (
    GDN_STATE_STORE_KIB,
    build_qwen35_prefill_graph,
    prefill_physical_capacity_kib,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_global import traffic_contract

MIB = 1024 * 1024


@lru_cache(maxsize=2)
def graph(mode: str):
    return build_qwen35_prefill_graph(vector_lanes=256, ffn_mode=mode)


def test_p38_full_graph_is_acyclic_and_has_all_32_layers_and_lm_head() -> None:
    ops = graph("full_h")
    counts = Counter(op["kind"] for op in ops)
    assert len(ops) == 328960
    assert counts["input_projection"] == 24 * 768
    assert counts["gqa_projection"] == 8 * 8 * 112
    assert counts["ffn_gate_up"] == 32 * 8 * 192
    assert counts["ffn_down"] == 32 * 8 * 32
    assert counts["x_load"] == counts["x_store"] == 32 * 8
    assert counts["gdn_state_store"] == 24
    assert counts["kv_store"] == 8 * 8
    assert counts["prefill_lm_barrier"] == counts["lm_head_gather"] == 1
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


def test_p38_external_traffic_covers_weights_checkpoints_state_and_kv() -> None:
    contract = traffic_contract(graph("full_h"))
    assert contract == {
        "body_weight_kib": 54050816,
        "lm_head_weight_kib": 124416,
        "activation_read_kib": 131104,
        "checkpoint_write_kib": 131072,
        "kv_write_kib": 16384,
        "gdn_state_write_kib": 49728,
        "noc_leaf_per_core_kib": 54503520,
    }
    assert contract["body_weight_kib"] * 1024 == 51.546875 * 1024 * MIB
    assert contract["lm_head_weight_kib"] == 121.5 * 1024
    assert contract["gdn_state_write_kib"] == 24 * GDN_STATE_STORE_KIB


def test_p38_full_h_capacity_correction_and_stream_capacity() -> None:
    assert prefill_physical_capacity_kib(1, "full_h") == {
        "group_buffers": 1,
        "ffn_mode": "full_h",
        "banks": 67,
        "capacity_kib": 4288,
        "capacity_mib": 4.1875,
        "full_h_live_set_kib": 4288,
        "stream_downacc_live_set_kib": None,
    }
    assert prefill_physical_capacity_kib(2, "full_h")["capacity_kib"] == 4288
    assert prefill_physical_capacity_kib(1, "stream_downacc")["capacity_kib"] == 4096
    assert prefill_physical_capacity_kib(2, "stream_downacc")["capacity_kib"] == 4224


def test_p38_gqa_causal_work_and_kv_write_count() -> None:
    counts = Counter(op["kind"] for op in graph("full_h"))
    # Eight GQA layers x sixteen heads x (1+...+8) visible KV tiles.
    assert counts["gqa_qk"] == counts["gqa_softmax"] == 8 * 16 * 36
    assert counts["gqa_pv"] == 2 * 8 * 16 * 36
    assert counts["gqa_context"] == 8 * 8 * 16
    assert counts["kv_store"] == 64


def test_p38_ffn_stream_preserves_downacc_order_and_weight_bytes() -> None:
    full = graph("full_h")
    stream = graph("stream_downacc")
    full_counts = Counter(op["kind"] for op in full)
    stream_counts = Counter(op["kind"] for op in stream)
    assert full_counts["ffn_down"] == 8192
    assert stream_counts["ffn_down"] == 786432
    assert len(stream) == 1107200
    assert traffic_contract(full)["body_weight_kib"] == traffic_contract(stream)["body_weight_kib"]
    by_name = {op["name"]: op for op in stream}
    previous = by_name["L0_FFN_m0_Down_h0_n0"]
    current = by_name["L0_FFN_m0_Down_h1_n0"]
    assert previous["id"] in current["deps"]
    assert current["weight_k_dim"] == 128
    assert current["external_transfer_kib"] == 16


def test_p38_layer_and_macroblock_checkpoint_dependencies() -> None:
    ops = graph("full_h")
    by_name = {op["name"]: op for op in ops}
    assert by_name["L0_FFN_m0_XStore"]["id"] in by_name["L0_XLoad_m1"]["deps"]
    assert by_name["L0_FFN_m7_XStore"]["id"] in by_name["L1_XLoad_m0"]["deps"]
    assert by_name["L31_FFN_m7_XStore"]["id"] in by_name["PrefillLMHeadBarrier"]["deps"]
    assert by_name["PrefillLMHeadBarrier"]["id"] in by_name["LMHeadGather"]["deps"]
    assert "lm_head" not in WEIGHT_KINDS


def test_p38_single_core_full_prefill_replay_and_traffic_audit() -> None:
    result = schedule_global_gdn(
        graph("full_h"),
        core_count=1,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
    )
    assert result["makespan_cycles_per_gdn_layer"] == 523689899
    assert result["operation_count"] == 328960
    assert result["shared_weight_operations"] == 89280
    assert result["dram_write_bytes"] == 201916416
    assert result["dram_total_bytes"] == result["noc_leaf_bytes"] == 55811604480
