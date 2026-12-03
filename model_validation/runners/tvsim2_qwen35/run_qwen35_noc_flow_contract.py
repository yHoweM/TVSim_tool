"""P71: candidate-specific NoC endpoint and flow contracts for Top8 plus control.

P70 covers compute-only topology smoke. This phase adds the shared-activation
store and DRAM memory controller as explicit endpoints so later traces cannot
silently treat DRAM/shared SRAM traffic as core-to-core traffic.
"""
from __future__ import annotations

import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_flow_contract/qwen35_noc_flow_contract_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p71_Qwen35_NoC源宿端点与流量契约_20261202.md"
WORK = OUTPUT.parent / "networks"

FLOW_SCHEMA = {
    "dram_read": {"source": "dram_mc", "destination": "consumer P or D node", "unit": "byte-addressed transaction fragments"},
    "dram_write": {"source": "producer P or D node", "destination": "dram_mc", "unit": "byte-addressed transaction fragments"},
    "shared_activation_write": {"source": "producer P or D node", "destination": "shared_activation", "unit": "128-byte interleaved store beats"},
    "shared_activation_read": {"source": "shared_activation", "destination": "consumer D node", "unit": "128-byte interleaved load beats"},
    "local_compute": {"source": "same node", "destination": "same node", "unit": "no NoC packet"},
}


def endpoint_mesh(p_cores: int, d_cores: int) -> dict[str, Any]:
    compute = p_cores + d_cores
    total = compute + 2
    columns = ceil(sqrt(total))
    rows = ceil(total / columns)
    links = 0
    lines = []
    for node in range(total):
        row, column = divmod(node, columns)
        neighbors = []
        if column + 1 < columns and node + 1 < total:
            neighbors.append(node + 1)
        if row + 1 < rows and node + columns < total:
            neighbors.append(node + columns)
        links += len(neighbors)
        lines.append(" ".join([
            f"router {node}", f"node {node}",
            *(f"router {neighbor}" for neighbor in neighbors),
        ]))
    return {
        "rows": rows,
        "columns": columns,
        "total_nodes": total,
        "router_links": links,
        "network_text": "\n".join(lines) + "\n",
    }


def candidate_contract(configuration: str, manifest: dict[str, Any]) -> dict[str, Any]:
    p = manifest["p_cores"]
    d = manifest["d_cores"]
    topology = endpoint_mesh(p, d)
    network_path = WORK / f"{configuration}.net"
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    compute = p + d
    return {
        "configuration": configuration,
        "policy": manifest["policy"],
        "endpoints": {
            "p_nodes": list(range(p)),
            "d_nodes": list(range(p, compute)),
            "shared_activation": compute,
            "dram_mc": compute + 1,
        },
        "p_only_retains_physical_d_nodes": True,
        "topology": topology,
        "network_file": str(network_path.relative_to(ROOT)),
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    candidates = [(item["configuration"], item["manifest"]) for item in p67["top8"]]
    candidates.append((p67["control"]["configuration"], p67["control"]["manifest"]))
    contracts = [candidate_contract(name, manifest) for name, manifest in candidates]
    document = {
        "schema": "tvsim.qwen35_noc_flow_contract.v1",
        "scope": {
            "coverage": "P67 Top8 plus control",
            "endpoint_rule": "all physical P and D nodes retained in both policies; shared activation and DRAM MC each add one explicit endpoint",
            "topology_rule": "candidate-specific near-square anynet grid; service-node placement is an interface assumption, not a floorplan",
            "flow_rule": "DRAM and shared-store traffic use their explicit service endpoints; local SRAM accesses never become NoC packets",
        },
        "input_sha256": {"P67": hashlib.sha256(P67.read_bytes()).hexdigest()},
        "flow_schema": FLOW_SCHEMA,
        "candidates": contracts,
        "limitations": [
            "This is an endpoint/flow contract, not a BookSim2 run or a performance result",
            "The single-MC and single-shared-store endpoints follow the current operation-level model; channel-level MC replication is not closed",
            "Service-node placement and link latency are not floorplan decisions and require later physical calibration",
            "No packet injection, Ramulator2, area, power or thermal result is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P71 — Qwen3.5-9B NoC源宿端点与流量契约", "",
        "日期：2026-12-02  ", "状态：为Top8＋control生成显式P/D/shared-SRAM/DRAM-MC端点与anynet网络，消除后续trace的隐式源宿假设。", "",
        "## 1. 端点规则", "",
        "- P节点编号为0..P−1，D节点紧随其后；P-only也保留全部物理D节点，不通过删除节点虚构更小NoC。",
        "- 在P＋D计算节点之外，分别增加一个shared-activation端点和一个DRAM-MC端点。",
        "- DRAM读写连接MC与对应P/D节点；shared activation读写连接共享存储与对应producer/consumer节点；本地SRAM访问不生成NoC包。",
        "- 每种候选使用独立近方形anynet。服务端点位置只是接口假设，不是floorplan或面积结论。", "",
        "## 2. 覆盖结果", "",
        "| 配置 | 总核数(P+D) | 总端点(含两个服务端点) | 网格 | router链路 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in contracts:
        p = len(row["endpoints"]["p_nodes"])
        d = len(row["endpoints"]["d_nodes"])
        topology = row["topology"]
        lines.append(
            f"| `{row['configuration']}` | {p+d} | {topology['total_nodes']} | "
            f"{topology['rows']}×{topology['columns']} | {topology['router_links']} |"
        )
    lines += [
        "", "## 3. 证据与下一步", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 网络：`model_validation/evidence/tvsim2_qwen35/qwen35_noc_flow_contract/networks/`",
        "- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_noc_flow_contract.py`", "",
        "下一步可从TVSim操作事件生成带真实source/destination/bytes的请求，再映射到这些网络。当前没有运行BookSim2，不能据此宣称NoC性能排名。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
