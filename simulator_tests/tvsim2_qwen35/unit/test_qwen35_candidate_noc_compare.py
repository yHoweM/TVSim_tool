from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/qwen35_candidate_noc_compare_v1.json"
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
EXPECTED = {
    "p1_sa1_d4t8_fixed_prefill": (1, 4, 8, 2080, 19),
    "p1_sa1_d8t16_fixed_prefill": (1, 8, 16, 3104, 19),
    "p4_sa1_d12t16_fixed_prefill": (4, 12, 16, 3872, 27),
    "p4_sa1_d16t16_fixed_prefill": (4, 16, 16, 3616, 35),
}


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P76 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p76_covers_four_real_top8_manifests_and_exact_anynet_sizes() -> None:
    evidence = _evidence()
    top8 = {row["configuration"] for row in json.loads(P67.read_text(encoding="utf-8"))["top8"]}
    assert {row["configuration"] for row in evidence["results"]} == set(EXPECTED)
    assert set(EXPECTED) <= top8
    for row in evidence["results"]:
        p, d, trees, _, _ = EXPECTED[row["configuration"]]
        assert (row["p_cores"], row["d_cores"], row["trees_per_core"]) == (p, d, trees)
        assert row["network"]["total_nodes"] == p + d + 2
        net_path = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/artifacts" / row["configuration"] / "anynet.net"
        assert len(net_path.read_text(encoding="utf-8").splitlines()) == p + d + 2


def test_p76_full_flow_exports_and_small_prefixes_are_conserved() -> None:
    evidence = _evidence()
    for row in evidence["results"]:
        flow_path = ROOT / row["flow_file"]
        flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
        assert len(flows) == row["full_event_flow_count"]
        assert hashlib.sha256(flow_path.read_bytes()).hexdigest() == row["flow_sha256"]
        assert sum(flow["bytes"] for flow in flows) == row["full_event_noc_bytes"] == 9389539328
        assert sum(flow["packet_count_256B"] for flow in flows) == row["full_event_packets"] == 36694272
        booksim = row["booksim"]
        assert booksim["scheduled_packets"] == EXPECTED[row["configuration"]][3] <= 4096
        assert booksim["injected_packets_derived"] == booksim["accepted_packets_derived"] == booksim["scheduled_packets"]
        assert row["selected_bytes"] == sum(flow["bytes"] for flow in flows[:booksim["flow_count"]])


def test_p76_per_flow_completions_and_feedback_delays_are_exact() -> None:
    evidence = _evidence()
    for row in evidence["results"]:
        booksim = row["booksim"]
        with (ROOT / booksim["completion_file"]).open(newline="", encoding="utf-8") as handle:
            completions = {int(item["flow_id"]): item for item in csv.DictReader(handle)}
        assert len(completions) == booksim["flow_count"]
        expected_delays = {}
        for index, flow in enumerate(booksim["flow_results"]):
            completion = completions[index]
            assert int(completion["expected_packets"]) == int(completion["accepted_packets"])
            extra = max(0, int(completion["completion_cycle"]) - flow["baseline_finish_cycle"])
            assert flow["extra_completion_delay_cycles"] == extra
            if extra:
                expected_delays[str(flow["op_id"])] = extra
        assert row["delays_by_op"] == expected_delays
        assert row["feedback_event"]["noc_completion_latency_by_op"] == expected_delays
        assert row["feedback_event"]["noc_leaf_bytes"] == row["full_event_noc_bytes"]
        assert row["feedback_cycles"] - row["baseline_cycles"] == row["cycle_change"] == EXPECTED[row["configuration"]][4]


def test_p76_d12_reproduces_p72_and_scope_is_not_final_ranking() -> None:
    evidence = _evidence()
    d12 = next(row for row in evidence["results"] if row["configuration"] == "p4_sa1_d12t16_fixed_prefill")
    assert d12["baseline_cycles"] == 71940033
    assert d12["feedback_cycles"] == 71940060
    assert d12["booksim"]["packet_latency_average_cycles"] == 498.417
    assert "not full-trace performance ranking" in evidence["scope"]["status"]
    assert "At most 4,096 early packets" in evidence["limitations"][0]
