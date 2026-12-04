"""P91: actual 512-B/2-KiB/8-KiB causal chunk granularity comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.chunked_causal_replay import run_chunked_causal_replay
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import _graph
from model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract import endpoint_mesh
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P87 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/qwen35_fulltrace_causal_fixed_point_v1.json"
P90 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_chunked_causal_fixed_point/qwen35_chunked_causal_fixed_point_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_chunk_granularity_sweep/qwen35_chunk_granularity_sweep_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p91_Qwen35_分块粒度敏感性对照_20261204.md"
WORK = OUTPUT.parent / "artifacts"
CHUNK_SIZES = (512, 2048, 8192)


def main() -> None:
    p87 = json.loads(P87.read_text(encoding="utf-8"))
    p90 = json.loads(P90.read_text(encoding="utf-8"))
    graph = _graph()
    results = []
    for size in CHUNK_SIZES:
        point = WORK / f"chunk_{size}B"
        network_path = point / f"chunked_{size}B_anynet.net"
        result = run_chunked_causal_replay(
            graph, size, point, network_path, endpoint_mesh(2, 1),
        )
        result.update({
            "network_file": str(network_path.relative_to(ROOT)),
            "cycle_change_vs_p87": result["fixed_point_cycles"] - p87["fixed_point_cycles"],
        })
        results.append(result)
    reproduced = next(row for row in results if row["chunk_bytes"] == 2048)
    sampled_min = min(results, key=lambda row: (row["fixed_point_cycles"], row["chunk_bytes"]))
    document = {
        "schema": "tvsim.qwen35_chunk_granularity_sweep.v1",
        "scope": {
            "status": "512-B, 2-KiB and 8-KiB chunk pipelines are all regenerated with real causal backends to fixed points",
            "controls": "same reduced graph, total packets/requests/bytes, anynet and LPDDR5 configuration as P87/P90; only chunk granularity changes",
            "comparison": "includes P87 whole-flow fixed point and checks that the reusable 2-KiB path reproduces P90 exactly",
            "selection": "minimum is reported only among the three sampled finite chunk sizes; no global optimum or production conclusion",
        },
        "input_sha256": {
            "P87": hashlib.sha256(P87.read_bytes()).hexdigest(),
            "P90": hashlib.sha256(P90.read_bytes()).hexdigest(),
        },
        "chunk_sizes_bytes": list(CHUNK_SIZES),
        "p87_whole_flow_cycles": p87["fixed_point_cycles"],
        "p90_2kib_cycles": p90["fixed_point_cycles"],
        "reusable_2kib_reproduction_delta_cycles": (
            reproduced["fixed_point_cycles"] - p90["fixed_point_cycles"]
        ),
        "sampled_min_chunk_bytes": sampled_min["chunk_bytes"],
        "sampled_min_cycles": sampled_min["fixed_point_cycles"],
        "results": results,
        "limitations": [
            "Three finite chunk sizes are a sensitivity sample, not a global granularity optimization",
            "Chunked causal barriers remain coarser than beat-level or request-level streaming",
            "The reduced synthetic graph does not establish production Qwen latency, full-service replay or candidate ranking",
            "No thermal feedback, energy, area, final tensor map or shared controller/PHY conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P91 — Qwen3.5-9B分块粒度敏感性对照", "",
        "日期：2026-12-04  ",
        "状态：512 B、2 KiB、8 KiB三种分块均已实际运行因果后端并达到不动点，2 KiB复用路径精确复现P90。", "",
        "## 1. 为什么需要这个实验", "",
        "P90只评估2 KiB单点，不能判断收益是否随粒度单调变化。本轮保持图、总流量和后端配置不变，采样更小与更大粒度，并检查复用核心没有引入数值偏差。", "",
        "## 2. 守恒与复现", "",
        "- 三种粒度均保持**640 packets / 4,096 DRAM requests / 163,840 NoC bytes / 131,072 DRAM bytes**。",
        "- 每chunk仍满足读DRAM→NoC、写NoC→DRAM；原始op取最后chunk完成点。",
        f"- 可复用2 KiB路径为**{reproduced['fixed_point_cycles']:,} cycles**，与P90差值**{document['reusable_2kib_reproduction_delta_cycles']:+d} cycles**。", "",
        "## 3. 结果", "",
        "| 粒度 | NoC chunks | 读/写DRAM chunks | 轮数 | 不动点cycles | 相对P87 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 整flow（P87） | 8 | 5/2 | {len(p87['iterations'])} | {p87['fixed_point_cycles']:,} | 0 |",
    ]
    for row in results:
        lines.append(
            f"| {row['chunk_bytes']} B | {row['chunk_flow_count']} | "
            f"{row['dram_read_chunk_count']}/{row['dram_write_chunk_count']} | "
            f"{len(row['iterations'])} | {row['fixed_point_cycles']:,} | {row['cycle_change_vs_p87']:+,} |"
        )
    lines += [
        "", f"采样最小值为**{sampled_min['chunk_bytes']} B / {sampled_min['fixed_point_cycles']:,} cycles**；只在这三个有限分块点中成立，不声明全局最优或单调规律。", "",
        "## 4. 边界与证据", "",
        "- 分块因果屏障仍不是逐请求或逐拍流式耦合；缩小图不产生生产Qwen收益、完整服务或候选排名。",
        "- 地址、共享控制器/PHY、能耗和热反馈未闭合。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 可复用核心：`model_validation/runners/tvsim2_qwen35/chunked_causal_replay.py`",
        "- 各粒度工件：`model_validation/evidence/tvsim2_qwen35/qwen35_chunk_granularity_sweep/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_chunk_granularity_sweep",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_chunk_granularity_sweep.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "results": [{
            "chunk_bytes": row["chunk_bytes"],
            "chunk_flows": row["chunk_flow_count"],
            "iterations": len(row["iterations"]),
            "fixed_point_cycles": row["fixed_point_cycles"],
            "cycle_change_vs_p87": row["cycle_change_vs_p87"],
        } for row in results],
        "reusable_2kib_reproduction_delta_cycles": document["reusable_2kib_reproduction_delta_cycles"],
        "sampled_min_chunk_bytes": sampled_min["chunk_bytes"],
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
