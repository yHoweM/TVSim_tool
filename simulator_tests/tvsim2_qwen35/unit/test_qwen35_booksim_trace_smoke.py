from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import select_trace_prefix

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_booksim_trace_smoke/qwen35_booksim_trace_smoke_v1.json"
P72 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"


def _evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P73 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p73_prefix_never_truncates_a_flow_or_exceeds_caps() -> None:
    flows = [
        {"packet_count_256B": 3},
        {"packet_count_256B": 4},
        {"packet_count_256B": 2},
        {"packet_count_256B": 1},
    ]
    assert select_trace_prefix(flows, max_flows=4, max_packets=8) == flows[:2]
    assert select_trace_prefix(flows, max_flows=1, max_packets=8) == flows[:1]


def test_p73_directed_trace_verifies_source_destination_and_start_cycles() -> None:
    evidence = _evidence()
    row = evidence["directed_cycle_check"]
    assert row["injection_events_source_pid_cycle"] == [
        [17, 0, 0], [4, 1, 1], [17, 2, 1], [17, 3, 3],
    ]
    assert row["scheduled_packets"] == 4
    assert row["injected_packets_derived"] == row["accepted_packets_derived"] == 4
    watch = (ROOT / row["watch_file"]).read_text(encoding="utf-8")
    assert "node17 | Enqueuing flit 0 (packet 0) at time 0." in watch
    assert "node17 | Enqueuing flit 3 (packet 3) at time 3." in watch


def test_p73_real_trace_is_exact_whole_flow_prefix_with_packet_conservation() -> None:
    evidence = _evidence()
    row = evidence["real_trace_prefix"]
    p72 = json.loads(P72.read_text(encoding="utf-8"))
    flows = [json.loads(line) for line in (ROOT / p72["flow_file"]).read_text(encoding="utf-8").splitlines()]
    selected = select_trace_prefix(flows)
    expected = "".join(
        f"{flow['start_cycle']} {flow['source']} {flow['destination']} {flow['packet_count_256B']}\n"
        for flow in selected
    )
    trace_path = ROOT / row["trace_file"]
    assert trace_path.read_text(encoding="utf-8") == expected
    assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == row["trace_sha256"]
    assert row["flow_count"] == len(selected) <= 256
    assert row["scheduled_packets"] == sum(flow["packet_count_256B"] for flow in selected) <= 4096
    assert row["selected_bytes"] == sum(flow["bytes"] for flow in selected)
    assert row["injected_packets_derived"] == row["accepted_packets_derived"] == row["scheduled_packets"]
    assert row["last_flow_id"] == selected[-1]["flow_id"]


def test_p73_scope_is_interface_smoke_not_full_trace_ranking() -> None:
    evidence = _evidence()
    for key in ("directed_cycle_check", "real_trace_prefix"):
        row = evidence[key]
        assert row["return_code"] in {0, 255}
        assert row["packet_latency_average_cycles"] > 0
        assert row["accepted_packet_rate_average"] > 0
        assert "Overall Traffic Statistics" in (ROOT / row["log_file"]).read_text(encoding="utf-8")
    assert evidence["full_trace_context"]["prefix_packet_fraction"] < 0.001
    assert "no cross-candidate ranking" in evidence["scope"]["status"]
    assert "leaf_occupancy_cycles" in evidence["limitations"][1]
