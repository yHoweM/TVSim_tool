"""P87: direction-correct whole-flow causal NoC/DRAM feedback to a fixed point."""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_joint_fixed_point import (
    SHARED_WEIGHT,
    _physical_dram_flows,
    _schedule,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import (
    _delay_rows,
    _export_flows,
    _graph,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract import endpoint_mesh
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback import (
    GLOBAL_CYCLE_PS,
    MEMORY_CYCLE_PS,
    _jsonl,
    build_request_trace,
    run_ramulator,
)

ROOT = Path(__file__).resolve().parents[3]
P86 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_joint_fixed_point/qwen35_fulltrace_joint_fixed_point_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/qwen35_fulltrace_causal_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p87_Qwen35_完整Trace方向因果联合闭环_20261204.md"
WORK = OUTPUT.parent / "artifacts"
MAX_ITERATIONS = 8


def _run_dram(
    flows: list[dict[str, Any]], label: str, stage: str, work: Path = WORK
) -> dict[str, Any]:
    requests = build_request_trace(flows)
    request_path = work / f"{label}_{stage}_requests.jsonl"
    completion_path = work / f"{label}_{stage}_completions.jsonl"
    _jsonl(request_path, requests)
    raw, run_stats = run_ramulator(requests)
    rows = []
    for request in requests:
        rows.append({
            "request_id": request["request_id"],
            "flow_id": request["flow_id"],
            "op_id": request["op_id"],
            "issue_cycle": request["issue_cycle"],
            **raw[request["request_id"]],
        })
    _jsonl(completion_path, rows)
    by_flow: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_flow.setdefault(row["flow_id"], []).append(row)
    flow_results = []
    for flow in flows:
        completed = by_flow[flow["flow_id"]]
        assert len(completed) == flow["bytes"] // 32
        completion_mem = max(row["observed_completion_memory_cycle"] for row in completed)
        completion_global = ceil(completion_mem * MEMORY_CYCLE_PS / GLOBAL_CYCLE_PS)
        flow_results.append({
            "flow_id": flow["flow_id"],
            "core": flow["core"],
            "op_id": flow["op_id"],
            "op_name": flow["op_name"],
            "requests": len(completed),
            "stage_start_cycle": flow["start_cycle"],
            "first_issue_cycle": min(row["issue_cycle"] for row in completed),
            "dram_completion_global_cycle": completion_global,
        })
    return {
        "stage": stage,
        "flow_count": len(flows),
        "request_count": len(requests),
        "request_bytes": sum(request["size_bytes"] for request in requests),
        "request_file": str(request_path.relative_to(ROOT)),
        "request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "queue_retries": run_stats["queue_retries"],
        "per_channel": run_stats["per_channel"],
        "flows": flow_results,
    }


def _completion_by_flow(document: dict[str, Any]) -> dict[str, int]:
    return {
        row["flow_id"]: row["dram_completion_global_cycle"]
        for row in document["flows"]
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p86 = json.loads(P86.read_text(encoding="utf-8"))
    graph = _graph()
    topology = endpoint_mesh(2, 1)
    network_path = WORK / "reduced_2p_causal_anynet.net"
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    noc_delays: dict[tuple[int, int], int] = {}
    dram_delays: dict[tuple[int, int], int] = {}
    iterations = []
    converged = False
    for iteration in range(MAX_ITERATIONS):
        event = _schedule(graph, noc_delays, dram_delays)
        flows = _export_flows(graph, event)
        physical = _physical_dram_flows(flows)
        reads = [flow for flow in physical if flow["flow_type"] == "dram_read"]
        writes = [flow for flow in flows if flow["flow_type"] == "dram_write"]
        label = f"causal_iter{iteration:02d}"

        read_dram = _run_dram(reads, label, "read_dram")
        read_done = _completion_by_flow(read_dram)
        shared_read_done = {
            flow["op_id"]: read_done[flow["flow_id"]]
            for flow in reads if flow["op_name"] == SHARED_WEIGHT
        }
        noc_starts = {}
        for flow in flows:
            if flow["flow_type"] == "dram_read":
                upstream = flow["flow_id"]
                if flow["op_name"] == SHARED_WEIGHT:
                    noc_starts[flow["flow_id"]] = shared_read_done[flow["op_id"]]
                else:
                    noc_starts[flow["flow_id"]] = read_done[upstream]
            else:
                noc_starts[flow["flow_id"]] = flow["start_cycle"]
        noc_rows = [
            (
                noc_starts[flow["flow_id"]], flow["source"], flow["destination"],
                flow["packet_count_256B"], flow["leaf_occupancy_cycles"], index,
            )
            for index, flow in enumerate(flows)
        ]
        sample_period = max(row[0] + row[4] for row in noc_rows) + sum(row[3] for row in noc_rows) + 1024
        booksim = _run_booksim(
            label, noc_rows, network_path, sample_period,
            completion=True, work=WORK,
        )
        noc_completion_path = WORK / f"{label}_completions.csv"
        noc_completions = _completions(noc_completion_path)
        assert set(noc_completions) == set(range(len(flows)))
        noc_done = {
            flow["flow_id"]: noc_completions[index]["completion_cycle"]
            for index, flow in enumerate(flows)
        }

        causal_writes = []
        for flow in writes:
            delayed = dict(flow)
            delayed["start_cycle"] = noc_done[flow["flow_id"]]
            causal_writes.append(delayed)
        write_dram = _run_dram(causal_writes, label, "write_dram")
        write_done = _completion_by_flow(write_dram)

        updated_noc: dict[tuple[int, int], int] = {}
        updated_dram: dict[tuple[int, int], int] = {}
        flow_results = []
        for index, flow in enumerate(flows):
            key = (flow["core"], flow["op_id"])
            start = flow["start_cycle"]
            leaf = flow["leaf_occupancy_cycles"]
            noc_completion = noc_completions[index]
            assert noc_completion["accepted_packets"] == flow["packet_count_256B"]
            assert noc_completion["first_injection_cycle"] >= noc_starts[flow["flow_id"]]
            ideal = start + leaf
            assert flow["finish_cycle"] == ideal + noc_delays.get(key, 0) + dram_delays.get(key, 0)
            if flow["flow_type"] == "dram_read":
                upstream = (
                    shared_read_done[flow["op_id"]]
                    if flow["op_name"] == SHARED_WEIGHT
                    else read_done[flow["flow_id"]]
                )
                dram_component = upstream - start
                noc_component = noc_done[flow["flow_id"]] - upstream - leaf
                final_completion = noc_done[flow["flow_id"]]
                dependency = "event start -> whole DRAM read -> whole NoC delivery"
            else:
                noc_component = noc_done[flow["flow_id"]] - start
                dram_component = write_done[flow["flow_id"]] - noc_done[flow["flow_id"]] - leaf
                final_completion = write_done[flow["flow_id"]]
                dependency = "event start -> whole NoC delivery -> whole DRAM write"
            assert noc_component >= 0 and dram_component >= 0
            assert final_completion == ideal + noc_component + dram_component
            if noc_component:
                updated_noc[key] = noc_component
            if dram_component:
                updated_dram[key] = dram_component
            flow_results.append({
                "flow_id": flow["flow_id"],
                "core": flow["core"],
                "op_id": flow["op_id"],
                "flow_type": flow["flow_type"],
                "dependency": dependency,
                "event_start_cycle": start,
                "event_ideal_finish_cycle": ideal,
                "noc_scheduled_start_cycle": noc_starts[flow["flow_id"]],
                "noc_first_injection_cycle": noc_completion["first_injection_cycle"],
                "noc_completion_cycle": noc_done[flow["flow_id"]],
                "dram_completion_cycle": (
                    write_done[flow["flow_id"]] if flow["flow_type"] == "dram_write"
                    else upstream
                ),
                "causal_final_completion_cycle": final_completion,
                "updated_noc_component_cycles": noc_component,
                "updated_dram_component_cycles": dram_component,
            })
        converged = updated_noc == noc_delays and updated_dram == dram_delays
        if converged:
            replay = _schedule(graph, updated_noc, updated_dram)
            assert _export_flows(graph, replay) == flows
            assert replay["makespan_cycles_per_gdn_layer"] == event["makespan_cycles_per_gdn_layer"]
        booksim.update({
            "completion_file": str(noc_completion_path.relative_to(ROOT)),
            "completion_sha256": hashlib.sha256(noc_completion_path.read_bytes()).hexdigest(),
        })
        iterations.append({
            "iteration": iteration,
            "input_noc_delays": _delay_rows(noc_delays),
            "input_dram_delays": _delay_rows(dram_delays),
            "updated_noc_delays": _delay_rows(updated_noc),
            "updated_dram_delays": _delay_rows(updated_dram),
            "makespan_cycles": event["makespan_cycles_per_gdn_layer"],
            "flow_count": len(flows),
            "packet_count": sum(flow["packet_count_256B"] for flow in flows),
            "noc_leaf_bytes": event["noc_leaf_bytes"],
            "dram_total_bytes": event["dram_total_bytes"],
            "dram_request_count": read_dram["request_count"] + write_dram["request_count"],
            "operation_count": event["operation_count"],
            "flows": flows,
            "flow_results": flow_results,
            "booksim": booksim,
            "read_dram": read_dram,
            "write_dram": write_dram,
            "fixed_point": converged,
        })
        if converged:
            break
        noc_delays = updated_noc
        dram_delays = updated_dram
    if not converged:
        raise RuntimeError(f"causal feedback did not converge in {MAX_ITERATIONS} iterations")

    baseline = iterations[0]
    final = iterations[-1]
    document = {
        "schema": "tvsim.qwen35_fulltrace_causal_fixed_point.v1",
        "scope": {
            "status": "all reduced-graph flows use direction-correct whole-flow causal backend dependencies and iterate to a fixed point",
            "read_dependency": "DRAM requests start at the event start; the corresponding NoC flow starts at the whole-flow DRAM completion",
            "write_dependency": "the NoC flow starts at the event start; all DRAM write requests start at or after the whole-flow NoC completion",
            "feedback_identity": "causal final completion = event start + leaf occupancy + NoC component + DRAM component for every flow",
            "component_convention": "the first causal stage contributes its full latency and the second contributes its latency beyond one leaf occupancy, matching the scheduler's single baseline transfer",
            "coverage": "whole-flow barriers on the reduced graph only; not beat/request-level coupling, production Qwen3.5-9B, full service or candidate ranking",
        },
        "input_sha256": {"P86": hashlib.sha256(P86.read_bytes()).hexdigest()},
        "network": topology,
        "network_file": str(network_path.relative_to(ROOT)),
        "production_context": {
            **p86["production_context"],
            "status": "not simulated in P87",
        },
        "reduced_trace": {
            "flow_count": final["flow_count"],
            "packet_count": final["packet_count"],
            "dram_read_requests": final["read_dram"]["request_count"],
            "dram_write_requests": final["write_dram"]["request_count"],
            "dram_request_count": final["dram_request_count"],
            "dram_total_bytes": final["dram_total_bytes"],
        },
        "baseline_cycles": baseline["makespan_cycles"],
        "fixed_point_cycles": final["makespan_cycles"],
        "cycle_change": final["makespan_cycles"] - baseline["makespan_cycles"],
        "p86_additive_fixed_point_cycles": p86["fixed_point_cycles"],
        "cycle_change_vs_p86": final["makespan_cycles"] - p86["fixed_point_cycles"],
        "iterations": iterations,
        "fixed_point_noc_delays": _delay_rows(noc_delays),
        "fixed_point_dram_delays": _delay_rows(dram_delays),
        "fixed_point_event_replay_verified": True,
        "limitations": [
            "Whole-flow barriers are causal but coarser than per-beat or per-request pipelining and can serialize transfers that real hardware overlaps",
            "The reduced graph does not establish production Qwen latency, full-service replay or candidate ranking",
            "The packed address layout and five independent channel models are not a final tensor map or shared controller/PHY implementation",
            "No thermal feedback, energy, area or measured-power conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P87 — Qwen3.5-9B完整Trace方向因果联合闭环", "",
        "日期：2026-12-04  ",
        "状态：缩小依赖图已按读DRAM→NoC、写NoC→DRAM的整flow依赖逐轮运行，并达到共同不动点。", "",
        "## 1. 为什么需要这个实验", "",
        "P86的两类后端从相同事件start独立运行，只形成加性包络。本轮闭合传输方向上的因果依赖，避免读数据未出DRAM就进入NoC、写数据未到NoC就发DRAM写请求。", "",
        "## 2. 因果配置与反馈恒等式", "",
        "- 读：事件start发出全部DRAM读请求；该物理flow完成后，对应NoC leaf flow才开始。广播读的两个leaf共享同一DRAM完成点。",
        "- 写：事件start启动NoC；该flow全部packet完成后，DRAM写请求才按128 B/global-cycle发出生效。",
        "- 每轮仍覆盖**8 flows / 640 packets / 3,072读请求 / 1,024写请求**。",
        "- 每条flow均验证`因果最终完成 = event start + leaf occupancy + NoC分量 + DRAM分量`；首个阶段计入完整延迟，第二阶段扣除一个基线leaf，避免重复计算。", "",
        "## 3. 结果", "",
        f"- 共**{len(iterations)}轮**（含最终验证轮）；makespan **{baseline['makespan_cycles']:,} → {final['makespan_cycles']:,} cycles（{document['cycle_change']:+,}）**。",
        f"- P86加性不动点为**{p86['fixed_point_cycles']:,} cycles**；P87与其差值为**{document['cycle_change_vs_p86']:+,} cycles**。两者组合语义不同，该差值不单独解释为硬件开销。",
        "- 最终轮两类映射均不动，调度重放保持逐flow时序；每轮packet、请求、bytes与操作数守恒。", "",
        "| 轮次 | makespan cycles | NoC packets | DRAM requests | 读/写retry | 不动点 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in iterations:
        lines.append(
            f"| {row['iteration']} | {row['makespan_cycles']:,} | {row['packet_count']} | "
            f"{row['dram_request_count']} | {row['read_dram']['queue_retries']}/{row['write_dram']['queue_retries']} | {row['fixed_point']} |"
        )
    lines += [
        "", "## 4. 边界与证据", "",
        "- 这是方向正确的**整flow屏障**，不是逐请求或逐拍流水；它可能串行化真实硬件可重叠的传输。",
        "- 缩小图结果不是生产Qwen延迟、完整服务或候选排名；地址、共享控制器/PHY和热反馈仍未闭合。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 每轮读DRAM、NoC、写DRAM工件：`model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_causal_fixed_point",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_fulltrace_causal_fixed_point.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "iterations": len(iterations),
        "baseline_cycles": baseline["makespan_cycles"],
        "fixed_point_cycles": final["makespan_cycles"],
        "p86_additive_cycles": p86["fixed_point_cycles"],
        "cycle_change_vs_p86": document["cycle_change_vs_p86"],
        "noc_packets_per_iteration": final["packet_count"],
        "dram_requests_per_iteration": final["dram_request_count"],
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
