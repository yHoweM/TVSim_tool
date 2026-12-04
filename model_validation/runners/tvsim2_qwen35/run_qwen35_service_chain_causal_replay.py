"""P89: actual three-request causal backend replay and P88 cached comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.fulltrace_causal_replay import run_causal_replay
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_joint_fixed_point import _schedule
from model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract import endpoint_mesh
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_service_chain_replay import (
    _graph,
    _request_completions,
)

ROOT = Path(__file__).resolve().parents[3]
P88 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_replay/qwen35_service_chain_replay_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_causal_replay/qwen35_service_chain_causal_replay_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p89_Qwen35_三请求真实因果后端重放_20261204.md"
WORK = OUTPUT.parent / "artifacts"


def main() -> None:
    p88 = json.loads(P88.read_text(encoding="utf-8"))
    graph = _graph()
    topology = endpoint_mesh(2, 1)
    network_path = WORK / "three_request_causal_anynet.net"
    result = run_causal_replay(graph, WORK, network_path, topology, max_iterations=24)
    noc_delays = {
        (row["core"], row["op_id"]): row["delay_cycles"]
        for row in result["fixed_point_noc_delays"]
    }
    dram_delays = {
        (row["core"], row["op_id"]): row["delay_cycles"]
        for row in result["fixed_point_dram_delays"]
    }
    final_event = _schedule(graph, noc_delays, dram_delays)
    completions = _request_completions(final_event)
    final = result["iterations"][-1]
    document = {
        "schema": "tvsim.qwen35_service_chain_causal_replay.v1",
        "scope": {
            "status": "all BookSim2 flows and all physical Ramulator2 requests of three dependent reduced requests are regenerated each iteration to a fixed point",
            "dependency": "read DRAM -> NoC and write NoC -> DRAM whole-flow barriers; requests remain sequentially dependent without overlapping arrivals",
            "broadcast": "shared DRAM reads are deduplicated per request-local op ID, never across requests; each request has its own weight read",
            "comparison": "actual three-request backend fixed point versus P88 cached-delay scheduler replay",
            "coverage": "reduced sequential service only; not production Qwen3.5-9B, overlapping service, beat/request-level coupling or candidate ranking",
        },
        "input_sha256": {"P88": hashlib.sha256(P88.read_bytes()).hexdigest()},
        "network": topology,
        "network_file": str(network_path.relative_to(ROOT)),
        "request_count": 3,
        "operation_count": final["operation_count"],
        "flow_count": final["flow_count"],
        "packet_count": final["packet_count"],
        "dram_physical_flow_count": final["dram_physical_flow_count"],
        "dram_read_requests": final["read_dram"]["request_count"],
        "dram_write_requests": final["write_dram"]["request_count"],
        "dram_request_count": final["dram_request_count"],
        "noc_leaf_bytes": final["noc_leaf_bytes"],
        "dram_total_bytes": final["dram_total_bytes"],
        **result,
        "p88_cached_feedback_cycles": p88["feedback_cycles"],
        "actual_vs_cached_cycles": result["fixed_point_cycles"] - p88["feedback_cycles"],
        "request_completions": completions,
        "cached_replay_equivalent": (
            result["fixed_point_cycles"] == p88["feedback_cycles"]
            and completions == p88["request_completions"]
        ),
        "limitations": [
            "Three synthetic requests are sequentially dependent and do not cover overlapping arrivals, queueing policy, CFG or variable Lout",
            "Whole-flow barriers are coarser than per-beat or per-request pipelining and may serialize overlappable hardware transfers",
            "The result is not production Qwen latency, throughput, energy, thermal behavior or candidate ranking",
            "Packed addresses and five independent channels are not a final tensor map or shared controller/PHY implementation",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P89 — Qwen3.5-9B三请求真实因果后端重放", "",
        "日期：2026-12-04  ",
        "状态：三请求服务链的全部NoC flow与物理DRAM请求已逐轮重新生成，并达到真实因果后端不动点。", "",
        "## 1. 为什么需要这个实验", "",
        "P88只复用单请求缓存延迟。本轮实际重跑三请求后端，检查请求间依赖和广播去重是否改变不动点，并验证可复用多请求因果重放核心。", "",
        "## 2. 配置", "",
        "- 使用P88三请求顺序依赖图；每请求四操作、两个P核，下一请求首操作依赖上一请求末操作。",
        "- 广播DRAM读按请求本地op ID去重，不跨请求共享；每个请求都有独立权重读。",
        f"- 每轮覆盖**{final['flow_count']} flows / {final['packet_count']} packets / {final['dram_physical_flow_count']}条物理DRAM flows**。",
        f"- 每轮真实执行**{final['read_dram']['request_count']}读请求 + {final['write_dram']['request_count']}写请求 = {final['dram_request_count']}请求**。", "",
        "## 3. 结果", "",
        f"- 共**{len(result['iterations'])}轮**；makespan **{result['baseline_cycles']:,} → {result['fixed_point_cycles']:,} cycles（{result['cycle_change']:+,}）**。",
        f"- P88缓存重放为**{p88['feedback_cycles']:,} cycles**；实际后端与缓存差值**{document['actual_vs_cached_cycles']:+,} cycles**，逐请求完成等价：**{document['cached_replay_equivalent']}**。",
        "- 最终轮两类延迟映射均不动，调度重放保持逐flow时序；每轮流量、请求数和操作数守恒。", "",
        "| 轮次 | makespan cycles | NoC packets | DRAM requests | 不动点 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in result["iterations"]:
        lines.append(
            f"| {row['iteration']} | {row['makespan_cycles']:,} | {row['packet_count']} | "
            f"{row['dram_request_count']} | {row['fixed_point']} |"
        )
    lines += [
        "", "| 请求 | 首个start | 最后finish | core-ops |", "|---|---:|---:|---:|",
    ]
    for row in completions:
        lines.append(
            f"| {row['request_id']} | {row['first_start_cycle']:,} | "
            f"{row['last_finish_cycle']:,} | {row['operation_count']} |"
        )
    lines += [
        "", "## 4. 边界与证据", "",
        "- 三请求仍是无重叠到达的顺序合成服务；整flow屏障不等于逐请求或逐拍流水。",
        "- 不产生生产Qwen延迟、吞吐、热或候选排名；地址和共享控制器/PHY仍未闭合。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 可复用核心：`model_validation/runners/tvsim2_qwen35/fulltrace_causal_replay.py`",
        "- 每轮工件：`model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_causal_replay/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_service_chain_causal_replay",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_service_chain_causal_replay.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "iterations": len(result["iterations"]),
        "flows": final["flow_count"],
        "packets": final["packet_count"],
        "dram_requests": final["dram_request_count"],
        "fixed_point_cycles": result["fixed_point_cycles"],
        "p88_cached_cycles": p88["feedback_cycles"],
        "actual_vs_cached_cycles": document["actual_vs_cached_cycles"],
        "cached_replay_equivalent": document["cached_replay_equivalent"],
        "request_completions": completions,
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
