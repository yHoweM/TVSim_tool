from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_flow_contract/qwen35_noc_flow_contract_v1.json"
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    if not EVIDENCE.is_file():
        pytest.skip("P71 evidence has not been generated")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_p71_covers_top8_control_and_physical_nodes(evidence: dict) -> None:
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    expected = set(p67["selection"]["configurations"]) | {
        p67["selection"]["control_configuration"]
    }
    assert {row["configuration"] for row in evidence["candidates"]} == expected
    for row in evidence["candidates"]:
        p = row["endpoints"]["p_nodes"]
        d = row["endpoints"]["d_nodes"]
        shared = row["endpoints"]["shared_activation"]
        mc = row["endpoints"]["dram_mc"]
        assert p and d
        assert set(p).isdisjoint(d)
        assert max(d) + 1 == shared
        assert shared + 1 == mc
        assert row["topology"]["total_nodes"] == len(p) + len(d) + 2
        assert row["p_only_retains_physical_d_nodes"]


def test_p71_anynet_files_are_connected_and_attach_each_node_once(evidence: dict) -> None:
    for row in evidence["candidates"]:
        total = row["topology"]["total_nodes"]
        adjacency = {node: set() for node in range(total)}
        attached = []
        for line in (ROOT / row["network_file"]).read_text(encoding="utf-8").splitlines():
            tokens = line.split()
            router = int(tokens[1])
            assert tokens[2:4] == ["node", str(router)]
            attached.append(router)
            for index in range(4, len(tokens), 2):
                neighbor = int(tokens[index + 1])
                adjacency[router].add(neighbor)
                adjacency[neighbor].add(router)
        assert attached == list(range(total))
        assert sum(map(len, adjacency.values())) == 2 * row["topology"]["router_links"]
        reached = {0}
        queue = deque([0])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor not in reached:
                    reached.add(neighbor)
                    queue.append(neighbor)
        assert reached == set(range(total))


def test_p71_flow_schema_has_explicit_service_endpoints(evidence: dict) -> None:
    flows = evidence["flow_schema"]
    assert flows["dram_read"]["source"] == "dram_mc"
    assert flows["dram_write"]["destination"] == "dram_mc"
    assert flows["shared_activation_write"]["destination"] == "shared_activation"
    assert flows["shared_activation_read"]["source"] == "shared_activation"
    assert flows["local_compute"]["unit"] == "no NoC packet"
    assert "byte-addressed" in flows["dram_read"]["unit"]


def test_p71_scope_does_not_claim_simulation_or_floorplan(evidence: dict) -> None:
    assert "not a BookSim2 run" in evidence["limitations"][0]
    assert "not floorplan" in evidence["limitations"][2]
