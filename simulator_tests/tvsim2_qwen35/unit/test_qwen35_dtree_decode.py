from __future__ import annotations

from collections import Counter, deque

import pytest

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import (
    build_dtree_decode_graph,
    dtree_gemv_cycles,
    independent_dtree_macs,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import traffic_contract

KIB = 1024
MIB = KIB * KIB


def test_p43_balanced_tree_rule_matches_64_and_128GBps() -> None:
    for batch in (1, 2, 4, 8):
        balanced_64 = 2 * batch
        assert dtree_gemv_cycles(128, 4096, batch, balanced_64) == 4103
        assert 64 * balanced_64 / batch == 128
        balanced_128 = 4 * batch
        assert dtree_gemv_cycles(128, 4096, batch, balanced_128) == 2055
        assert 64 * balanced_128 / batch == 256


def test_p43_dtree_graph_is_acyclic_and_has_shared_linear_but_replicated_state() -> None:
    ops = build_dtree_decode_graph(batch=2, history_tokens=1024, trees=4)
    counts = Counter(op["kind"] for op in ops)
    assert len(ops) == 43394
    assert counts["decode_linear"] == 11160
    assert counts["gdn_state_read"] == counts["gdn_state_store"] == 24 * 2
    assert counts["kv_read"] == 256 * 2
    assert counts["lm_head"] == 1940
    assert counts["decode_lm_barrier"] == counts["lm_head_gather"] == 1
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


def test_p43_interbatch_state_and_kv_lifetimes_are_explicit() -> None:
    ops = build_dtree_decode_graph(batch=2, history_tokens=1024, trees=4)
    by_name = {op["name"]: op for op in ops}
    assert by_name["L0_StateStore_b0"]["id"] in by_name["L0_StateLoad_b1"]["deps"]
    kv_load = by_name["L3_KVRead_g0_t0_b1"]
    for head in range(4):
        previous_pv = by_name[f"L3_PV_h{head}_t8_n1_current_b0"]
        assert previous_pv["id"] in kv_load["deps"]
    assert by_name["L0_QKV_n0"]["gemm_m"] == 2
    assert by_name["L0_QKV_n0"]["external_transfer_kib"] == 512
    assert by_name["L0_QKV_n0"]["weight_consumer_bytes_per_cycle"] == 128
    assert by_name["L0_QKV_n0"]["duration"] == 4103


@pytest.mark.parametrize("batch,trees", [(1, 2), (2, 4), (4, 8), (8, 16)])
def test_p43_every_batch_has_exact_macs_and_external_bytes(batch: int, trees: int) -> None:
    ops = build_dtree_decode_graph(batch=batch, history_tokens=1024, trees=trees)
    measured = decode_macs_per_core(ops)
    expected = independent_dtree_macs(batch, 1024)
    assert measured["body"] == expected["body"]
    assert measured["lm_head_padded"] == expected["lm_head"]
    assert measured["total_padded"] == expected["total"]
    contract = traffic_contract(ops)
    assert contract["body_weight_kib"] == 6598 * 1024
    assert contract["lm_head_weight_kib"] == 1940 * 512
    assert contract["gqa_kv_read_kib"] == 16 * 1024 * batch
    assert contract["gdn_state_read_kib"] == contract["gdn_state_write_kib"] == 24 * 2072 * batch
    assert contract["activation_read_kib"] == 132 * batch


def test_p43_single_dcore_balanced_b1_event_replay() -> None:
    ops = build_dtree_decode_graph(batch=1, history_tokens=1024, trees=2)
    result = schedule_global_gdn(
        ops,
        core_count=1,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
    )
    assert result["makespan_cycles_per_gdn_layer"] == 64729745
    assert result["operation_count"] == 29218
    assert result["dram_weight_bytes"] == (6598 + 970) * MIB
    assert result["dram_kv_read_bytes"] == 16 * MIB
    assert result["dram_total_bytes"] == result["noc_leaf_bytes"] == 7865748 * KIB



def test_p43_evidence_has_15_rows_and_balanced_cycle_knees() -> None:
    import json
    from pathlib import Path
    evidence = json.loads(Path(
        "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_decode/qwen35_dtree_decode_v1.json"
    ).read_text())
    assert len(evidence["results"]) == 15
    for batch in (1, 2, 4, 8):
        summary = evidence["summary"]["by_batch"][f"B{batch}"]
        assert summary["balanced_trees_at_64GBps"] == 2 * batch
        assert summary["smallest_tree_within_1pct_of_best_cycles"] == 2 * batch
        balanced = next(
            row for row in evidence["results"]
            if row["batch"] == batch and row["trees"] == 2 * batch
            and row["dram_bytes_per_cycle"] == 128
        )
        assert balanced["energy_model"]["energy_per_batch_j"] == pytest.approx(
            balanced["energy_model"]["energy_j"] / batch, rel=1e-12
        )
        assert balanced["energy_model"]["edp_per_batch_j_s"] == pytest.approx(
            balanced["energy_model"]["edp_j_s"] / batch, rel=1e-12
        )


def test_p43_b8_dtree_trades_latency_for_large_energy_edp_savings() -> None:
    import json
    from pathlib import Path
    evidence = json.loads(Path(
        "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_decode/qwen35_dtree_decode_v1.json"
    ).read_text())
    row = next(row for row in evidence["results"] if row["configuration"] == "d1_b8_t16_64GBps")
    comparison = row["p_only_comparison"]
    assert comparison["speedup"] == pytest.approx(0.8591967498031282)
    assert comparison["energy_per_batch_reduction_percent"] == pytest.approx(79.5109964076945)
    assert comparison["edp_per_batch_reduction_percent"] == pytest.approx(76.1533041215528)
    assert comparison["noc_bytes_reduction_percent"] == pytest.approx(84.49573183141364)
    assert comparison["dram_bytes_reduction_percent"] == pytest.approx(0.02617260649669939)
    assert row["dtree_end_to_end_utilization"] == pytest.approx(0.7576911934951096)


def test_p43_128GBps_comparison_uses_the_p40_128GBps_baseline() -> None:
    import json
    from pathlib import Path
    evidence = json.loads(Path(
        "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_decode/qwen35_dtree_decode_v1.json"
    ).read_text())
    for trees in (16, 32):
        row = next(
            row for row in evidence["results"]
            if row["batch"] == 8 and row["trees"] == trees and row["dram_bytes_per_cycle"] == 256
        )
        assert row["p_only_comparison"]["configuration"] == "8p_broadcast_128GBps"
        assert 0.85 < row["p_only_comparison"]["speedup"] < 0.86
        assert row["p_only_comparison"]["energy_per_batch_reduction_percent"] > 79
