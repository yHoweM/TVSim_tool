"""P70: exact-endpoint BookSim2 anynet smoke for every Top8 core count.

Each candidate gets its own near-square router grid with exactly one compute
node per router. Uniform low-rate traffic validates the interface only; these
rows are not cross-candidate performance rankings or P/D destination traces.
"""
from __future__ import annotations

import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
import re
import subprocess
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
BOOKSIM = ROOT / "third_party/booksim2/src/booksim"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_anynet_topology_smoke/qwen35_anynet_topology_smoke_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p70_Qwen35_Top8任意端点AnyNet接口校验_20261202.md"
WORK = OUTPUT.parent / "artifacts"
RATE = 0.01


def mesh_file(total_nodes: int) -> tuple[str, int, int, int]:
    if total_nodes < 2:
        raise ValueError("at least two endpoints are required")
    columns = ceil(sqrt(total_nodes))
    rows = ceil(total_nodes / columns)
    links = 0
    lines = []
    for node in range(total_nodes):
        row, column = divmod(node, columns)
        neighbors = []
        if column + 1 < columns and node + 1 < total_nodes:
            neighbors.append(node + 1)
        if row + 1 < rows and node + columns < total_nodes:
            neighbors.append(node + columns)
        links += len(neighbors)
        lines.append(" ".join([
            f"router {node}", f"node {node}",
            *(f"router {neighbor}" for neighbor in neighbors),
        ]))
    return "\n".join(lines) + "\n", rows, columns, links


def _metric(output: str, name: str) -> float:
    overall = output.split("====== Overall Traffic Statistics ======", 1)[1]
    match = re.search(rf"^{re.escape(name)} = ([0-9.eE+-]+)", overall, re.MULTILINE)
    if not match:
        raise ValueError(f"missing metric {name}")
    return float(match.group(1))


def run_point(total_nodes: int) -> dict[str, Any]:
    network_text, rows, columns, links = mesh_file(total_nodes)
    stem = f"anynet_n{total_nodes}"
    network_path = WORK / f"{stem}.net"
    config_path = WORK / f"{stem}.cfg"
    log_path = WORK / f"{stem}.log"
    network_path.write_text(network_text, encoding="utf-8")
    config_path.write_text(f"""topology = anynet;
routing_function = min;
network_file = {network_path};
traffic = uniform;
use_read_write = 0;
packet_size = 1;
channel_width = 2048;
num_vcs = 4;
vc_buf_size = 8;
wait_for_tail_credit = 1;
vc_allocator = islip;
sw_allocator = islip;
alloc_iters = 1;
credit_delay = 2;
routing_delay = 0;
vc_alloc_delay = 1;
sw_alloc_delay = 1;
input_speedup = 2;
output_speedup = 1;
internal_speedup = 1.0;
sim_type = latency;
warmup_periods = 1;
sample_period = 1000;
injection_rate = {RATE};
""", encoding="utf-8")
    command = [str(BOOKSIM), str(config_path)]
    completed = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode not in {0, 255} or "====== Overall Traffic Statistics ======" not in completed.stdout:
        raise RuntimeError(f"BookSim2 anynet N={total_nodes} failed; see {log_path}")
    return {
        "total_nodes": total_nodes,
        "rows": rows,
        "columns": columns,
        "router_count": total_nodes,
        "compute_node_count": total_nodes,
        "undirected_router_links": links,
        "requested_injection_rate": RATE,
        "accepted_packet_rate_average": _metric(completed.stdout, "Accepted packet rate average"),
        "packet_latency_average_cycles": _metric(completed.stdout, "Packet latency average"),
        "hops_average": _metric(completed.stdout, "Hops average"),
        "return_code": completed.returncode,
        "network_file": str(network_path.relative_to(ROOT)),
        "config_file": str(config_path.relative_to(ROOT)),
        "log_file": str(log_path.relative_to(ROOT)),
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    manifests = [item["manifest"] for item in p67["top8"]]
    manifests.append(p67["control"]["manifest"])
    core_counts = sorted({item["total_cores"] for item in manifests})
    results = [run_point(count) for count in core_counts]
    document = {
        "schema": "tvsim.qwen35_anynet_topology_smoke.v1",
        "scope": {
            "coverage": "every distinct total-core count in P67 Top8 plus control",
            "mapping": "one compute node per router, exact N routers and N nodes, near-square grid with no padded inactive endpoint",
            "traffic": "uniform low-rate smoke; not P/D destination traces and not a performance ranking",
            "bandwidth": "2048-bit flit, one flit per packet",
        },
        "input_sha256": {"P67": hashlib.sha256(P67.read_bytes()).hexdigest()},
        "core_counts": core_counts,
        "results": results,
        "limitations": [
            "Anynet grids are candidate-specific interface topologies, not a final floorplan or router-area model",
            "Uniform traffic is not a TVSim-derived destination trace and cannot rank P/D candidates",
            "No NoC power, area, thermal, BookSim2-TVSim feedback or Ramulator2 result is produced in this phase",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P70 — Qwen3.5-9B Top8任意端点AnyNet接口校验", "",
        "日期：2026-12-02  ", "状态：为Top8＋control涉及的全部总核数生成精确端点anynet网格，并通过BookSim2 smoke。", "",
        "## 1. 为什么需要本轮", "",
        "P69的4×4只适用于16端点接口探针，不能冻结P4＋D12。P70改为每个候选独立建网：N个router、N个compute node、每router连接一个node，不添加填充或假想的空闲端点。", "",
        "## 2. 接口结果", "",
        "| 总核数 | 网格 | Router/Node数 | 双向router链路 | 平均packet延迟 cycles | accepted packet/node/cycle |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['total_nodes']} | {row['rows']}×{row['columns']} | "
            f"{row['router_count']}/{row['compute_node_count']} | {row['undirected_router_links']} | "
            f"{row['packet_latency_average_cycles']:.6f} | {row['accepted_packet_rate_average']:.9f} |"
        )
    lines += [
        "", "所有点均使用0.01 packet/node/cycle的uniform低负载，仅验证anynet配置、路由和返回统计。不同核数的延迟不是架构排名，因为尚未注入候选真实目的端trace，也没有统一floorplan和面积。", "",
        "## 3. 证据与复现", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 网络、配置和日志：`model_validation/evidence/tvsim2_qwen35/qwen35_anynet_topology_smoke/artifacts/`",
        "- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_anynet_topology_smoke.py`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_anynet_topology_smoke",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_anynet_topology_smoke.py",
        "```", "",
        "下一步可将候选特定的P/D源宿trace映射到这些anynet网络；在此之前不宣称跨候选NoC精细排名。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
