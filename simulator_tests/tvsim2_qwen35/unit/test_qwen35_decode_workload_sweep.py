from __future__ import annotations

from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    build_qwen35_decode_graph,
    decode_macs_per_core,
    independent_decode_macs_per_core,
    lm_head_tiles_per_core,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import traffic_contract
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_workload_sweep import workload_cases


def test_p41_case_grid_and_cached_decode_position_semantics() -> None:
    cases = workload_cases()
    assert len(cases) == 15
    assert len({case["name"] for case in cases}) == 15
    first = [case for case in cases if case["phase"] == "first_cached_decode"]
    assert {(case["batch"], case["input_tokens"]) for case in first} == {
        (batch, lin) for batch in (1, 2, 4, 8) for lin in (256, 512, 1024)
    }
    assert all(case["decode_step"] == 1 for case in first)
    assert all(case["history_tokens"] == case["input_tokens"] for case in first)
    last = {case["output_tokens"]: case for case in cases if case["phase"] == "last_cached_decode"}
    for lout in (256, 512, 1024):
        case = last[lout]
        assert case["decode_step"] == lout - 1
        assert case["history_tokens"] == 1024 + lout - 2
        assert case["decode_step"] + 1 == lout
    assert [last[lout]["history_tokens"] for lout in (256, 512, 1024)] == [1278, 1534, 2046]


def test_p41_every_workload_has_exact_macs_bytes_and_full_vocab() -> None:
    for case in workload_cases():
        batch = case["batch"]
        history = case["history_tokens"]
        ops = build_qwen35_decode_graph(batch=batch, history_tokens=history)
        measured = decode_macs_per_core(ops)
        independent = independent_decode_macs_per_core(batch, history)
        assert measured["body"] == independent["body"], case["name"]
        assert measured["total_padded"] == independent["total_padded"], case["name"]
        lm_tiles = len([op for op in ops if op["kind"] == "lm_head"])
        assert lm_tiles == lm_head_tiles_per_core(batch)
        assert batch * lm_tiles >= 1940
        assert batch * lm_tiles - 1940 < batch
        contract = traffic_contract(ops)
        assert contract["body_weight_kib"] == 6598 * 1024
        assert contract["lm_head_weight_kib"] == 512 * lm_tiles
        assert contract["gqa_kv_read_kib"] == 16 * history
        assert contract["gqa_kv_append_kib"] == 16
        assert contract["gdn_state_read_kib"] == contract["gdn_state_write_kib"] == 24 * 2072


def test_p41_nonaligned_lout_endpoints_have_fractional_tail_bytes() -> None:
    for history, tail in ((1278, 126), (1534, 126), (2046, 126)):
        ops = build_qwen35_decode_graph(batch=8, history_tokens=history)
        group0 = [
            op for op in ops
            if op["kind"] == "kv_read" and op["name"].startswith("L3_KVRead_g0_")
        ]
        assert group0[-1]["kv_tokens"] == tail
        assert group0[-1]["external_transfer_kib"] == tail / 2
        assert traffic_contract(ops)["gqa_kv_read_kib"] == 16 * history
