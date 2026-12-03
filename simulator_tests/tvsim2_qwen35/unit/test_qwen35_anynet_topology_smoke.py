from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import pytest

from model_validation.runners.tvsim2_qwen35.run_qwen35_anynet_topology_smoke import mesh_file

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_anynet_topology_smoke/qwen35_anynet_topology_smoke_v1.json"


@pytest.mark.parametrize("nodes", [5, 9, 10, 12, 16, 20])
def test_p70_mesh_has_exact_nodes_and_connected_bidirectional_links(nodes: int) -> None:
    text, rows, columns, links = mesh_file(nodes)
    assert rows * columns >= nodes
    adjacency = {node: set() for node in range(nodes)}
    attached = []
    for line in text.splitlines():
        tokens = line.split()
        router = int(tokens[1])
        assert tokens[0] == "router"
        assert tokens[2:4] == ["node", str(router)]
        attached.append(router)
        for index in range(4, len(tokens), 2):
            neighbor = int(tokens[index + 1])
            adjacency[router].add(neighbor)
            adjacency[neighbor].add(router)
    assert attached == list(range(nodes))
    assert sum(map(len, adjacency.values())) == 2 * links
    reached = {0}
    queue = deque([0])
    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
            if neighbor not in reached:
                reached.add(neighbor)
                queue.append(neighbor)
    assert reached == set(range(nodes))


def test_p70_evidence_covers_all_top8_core_counts() -> None:
    if not EVIDENCE.is_file():
        pytest.skip("P70 evidence has not been generated")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert evidence["core_counts"] == [5, 9, 10, 12, 16, 20]
    assert len(evidence["results"]) == 6
    for row in evidence["results"]:
        nodes = row["total_nodes"]
        assert row["router_count"] == row["compute_node_count"] == nodes
        text, rows, columns, links = mesh_file(nodes)
        assert (ROOT / row["network_file"]).read_text(encoding="utf-8") == text
        assert row["rows"] == rows and row["columns"] == columns
        assert row["undirected_router_links"] == links


def test_p70_all_booksim_runs_returned_complete_statistics() -> None:
    if not EVIDENCE.is_file():
        pytest.skip("P70 evidence has not been generated")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    for row in evidence["results"]:
        assert row["return_code"] in {0, 255}
        assert row["accepted_packet_rate_average"] > 0
        assert row["packet_latency_average_cycles"] > 0
        assert row["hops_average"] > 0
        assert "Overall Traffic Statistics" in (ROOT / row["log_file"]).read_text(encoding="utf-8")


def test_p70_scope_does_not_claim_cross_candidate_ranking() -> None:
    if not EVIDENCE.is_file():
        pytest.skip("P70 evidence has not been generated")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert "not a performance ranking" in evidence["scope"]["traffic"]
    assert "cannot rank" in evidence["limitations"][1]
