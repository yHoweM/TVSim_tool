"""P86: all-flow NoC/DRAM additive feedback to a fixed point on a reduced graph."""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import (
    CORE_COUNT,
    D_CORES,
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
P85 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_noc_fixed_point/qwen35_fulltrace_noc_fixed_point_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_joint_fixed_point/qwen35_fulltrace_joint_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p86_Qwen35_完整Trace联合加性回灌_20261204.md"
WORK = OUTPUT.parent / "artifacts"
MAX_ITERATIONS = 8
SHARED_WEIGHT = "Stage1_SharedWeight"


def _schedule(
    graph: list[dict[str, Any]],
    noc_delays: dict[tuple[int, int], int],
    dram_delays: dict[tuple[int, int], int],
) -> dict[str, Any]:
    return schedule_global_gdn(
        graph,
        core_count=CORE_COUNT,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
        dram_arbitration="round_robin",
        sa_count=1,
        noc_completion_latency_by_core_op=noc_delays,
        external_completion_latency_by_core_op=dram_delays,
        collect_trace=True,
    )


def _physical_dram_flows(flows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    shared_seen = False
    for flow in flows:
        if flow["op_name"] == SHARED_WEIGHT:
            if shared_seen:
                continue
            shared_seen = True
        selected.append(flow)
    assert shared_seen
    return selected


def _updated_noc_delays(
    flows: list[dict[str, Any]],
    completions: dict[int, dict[str, int]],
    previous_noc: dict[tuple[int, int], int],
    previous_dram: dict[tuple[int, int], int],
) -> tuple[dict[tuple[int, int], int], list[dict[str, Any]]]:
    updated: dict[tuple[int, int], int] = {}
    results = []
    for index, flow in enumerate(flows):
        completion = completions[index]
        assert completion["expected_packets"] == flow["packet_count_256B"]
        assert completion["accepted_packets"] == flow["packet_count_256B"]
        assert completion["first_injection_cycle"] >= flow["start_cycle"]
        key = (flow["core"], flow["op_id"])
        old_noc = previous_noc.get(key, 0)
        old_dram = previous_dram.get(key, 0)
        ideal_finish = flow["start_cycle"] + flow["leaf_occupancy_cycles"]
        assert flow["finish_cycle"] == ideal_finish + old_noc + old_dram
        extra = max(0, completion["completion_cycle"] - ideal_finish)
        if extra:
            updated[key] = extra
        results.append({
            "flow_id": flow["flow_id"],
            "core": flow["core"],
            "op_id": flow["op_id"],
            "ideal_finish_cycle": ideal_finish,
            "previous_noc_extra_cycles": old_noc,
            "previous_dram_extra_cycles": old_dram,
            "booksim_first_injection_cycle": completion["first_injection_cycle"],
            "booksim_completion_cycle": completion["completion_cycle"],
            "updated_noc_extra_cycles": extra,
        })
    return updated, results


def _run_dram(
    flows: list[dict[str, Any]], label: str
) -> tuple[dict[tuple[int, int], int], dict[str, Any]]:
    physical = _physical_dram_flows(flows)
    requests = build_request_trace(physical)
    request_path = WORK / f"{label}_dram_requests.jsonl"
    completion_path = WORK / f"{label}_dram_completions.jsonl"
    _jsonl(request_path, requests)
    raw, run_stats = run_ramulator(requests)
    completion_rows = []
    for request in requests:
        completion_rows.append({
            "request_id": request["request_id"],
            "flow_id": request["flow_id"],
            "op_id": request["op_id"],
            **raw[request["request_id"]],
        })
    _jsonl(completion_path, completion_rows)
    by_flow: dict[str, list[dict[str, Any]]] = {}
    for row in completion_rows:
        by_flow.setdefault(row["flow_id"], []).append(row)
    physical_results = []
    representative: dict[int, int] = {}
    for flow in physical:
        rows = by_flow[flow["flow_id"]]
        assert len(rows) == flow["bytes"] // 32
        completion_mem = max(row["observed_completion_memory_cycle"] for row in rows)
        completion_global = ceil(completion_mem * MEMORY_CYCLE_PS / GLOBAL_CYCLE_PS)
        ideal_finish = flow["start_cycle"] + flow["leaf_occupancy_cycles"]
        extra = max(0, completion_global - ideal_finish)
        if flow["op_name"] == SHARED_WEIGHT:
            representative[flow["op_id"]] = extra
        physical_results.append({
            "flow_id": flow["flow_id"],
            "core": flow["core"],
            "op_id": flow["op_id"],
            "op_name": flow["op_name"],
            "flow_type": flow["flow_type"],
            "requests": len(rows),
            "ideal_finish_cycle": ideal_finish,
            "ramulator_completion_global_cycle": completion_global,
            "updated_dram_extra_cycles": extra,
        })
    updated: dict[tuple[int, int], int] = {}
    for flow in flows:
        key = (flow["core"], flow["op_id"])
        if flow["op_name"] == SHARED_WEIGHT:
            extra = representative[flow["op_id"]]
        else:
            extra = next(
                row["updated_dram_extra_cycles"] for row in physical_results
                if row["flow_id"] == flow["flow_id"]
            )
        if extra:
            updated[key] = extra
    document = {
        "physical_flow_count": len(physical),
        "noc_flow_count": len(flows),
        "broadcast_dram_reads_deduplicated": len(flows) - len(physical),
        "request_count": len(requests),
        "request_bytes": sum(request["size_bytes"] for request in requests),
        "request_file": str(request_path.relative_to(ROOT)),
        "request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "queue_retries": run_stats["queue_retries"],
        "per_channel": run_stats["per_channel"],
        "flows": physical_results,
    }
    return updated, document


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p85 = json.loads(P85.read_text(encoding="utf-8"))
    graph = _graph()
    topology = endpoint_mesh(CORE_COUNT, D_CORES)
    network_path = WORK / "reduced_2p_joint_anynet.net"
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    noc_delays: dict[tuple[int, int], int] = {}
    dram_delays: dict[tuple[int, int], int] = {}
    iterations = []
    converged = False
    for iteration in range(MAX_ITERATIONS):
        event = _schedule(graph, noc_delays, dram_delays)
        flows = _export_flows(graph, event)
        physical = _physical_dram_flows(flows)
        assert sum(flow["bytes"] for flow in physical) == event["dram_total_bytes"]
        rows = [
            (
                flow["start_cycle"], flow["source"], flow["destination"],
                flow["packet_count_256B"], flow["leaf_occupancy_cycles"], index,
            )
            for index, flow in enumerate(flows)
        ]
        sample_period = max(row[0] + row[4] for row in rows) + sum(row[3] for row in rows) + 1024
        label = f"joint_iter{iteration:02d}"
        booksim = _run_booksim(
            label, rows, network_path, sample_period,
            completion=True, work=WORK,
        )
        noc_completion_path = WORK / f"{label}_completions.csv"
        noc_completions = _completions(noc_completion_path)
        assert set(noc_completions) == set(range(len(flows)))
        updated_noc, noc_results = _updated_noc_delays(
            flows, noc_completions, noc_delays, dram_delays,
        )
        updated_dram, dram = _run_dram(flows, label)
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
            "dram_request_count": dram["request_count"],
            "operation_count": event["operation_count"],
            "flows": flows,
            "noc_flow_results": noc_results,
            "booksim": booksim,
            "dram": dram,
            "fixed_point": converged,
        })
        if converged:
            break
        noc_delays = updated_noc
        dram_delays = updated_dram
    if not converged:
        raise RuntimeError(f"joint feedback did not converge in {MAX_ITERATIONS} iterations")

    baseline = iterations[0]
    final = iterations[-1]
    document = {
        "schema": "tvsim.qwen35_fulltrace_joint_fixed_point.v1",
        "scope": {
            "status": "all NoC flows and all physical DRAM requests of the P85 reduced graph are rerun until both delay maps reach a fixed point",
            "combination": "for each core/op, finish = start + leaf occupancy + NoC extra + DRAM extra; both extras use the same current event start and replace their previous values",
            "physical_meaning": "additive independent-backend completion envelope, not request-level simultaneous NoC/DRAM co-simulation or a claim that both transfers are physically serialized",
            "dram": "five independent x16 LPDDR5-6400 channels; all 32-B requests; one physical read for the broadcast weight and the same DRAM extra applied to both leaf deliveries",
            "coverage": "full trace of the reduced graph only; not production Qwen3.5-9B, complete service replay or candidate ranking",
        },
        "input_sha256": {"P85": hashlib.sha256(P85.read_bytes()).hexdigest()},
        "network": topology,
        "network_file": str(network_path.relative_to(ROOT)),
        "production_context": {
            **p85["production_context"],
            "status": "not simulated in P86",
        },
        "reduced_trace": {
            "flow_count": final["flow_count"],
            "packet_count": final["packet_count"],
            "dram_physical_flow_count": final["dram"]["physical_flow_count"],
            "dram_request_count": final["dram_request_count"],
            "dram_request_bytes": final["dram"]["request_bytes"],
            "noc_leaf_bytes": final["noc_leaf_bytes"],
            "dram_total_bytes": final["dram_total_bytes"],
        },
        "baseline_cycles": baseline["makespan_cycles"],
        "fixed_point_cycles": final["makespan_cycles"],
        "cycle_change": final["makespan_cycles"] - baseline["makespan_cycles"],
        "iterations": iterations,
        "fixed_point_noc_delays": _delay_rows(noc_delays),
        "fixed_point_dram_delays": _delay_rows(dram_delays),
        "fixed_point_event_replay_verified": True,
        "limitations": [
            "The reduced graph validates all-flow joint feedback mechanics, not production-scale Qwen latency",
            "BookSim2 and Ramulator2 run independently from the same event starts; their extra delays are added without request-level cross-backpressure",
            "The deterministic packed address layout and five independent channel models are not a final tensor map or shared controller/PHY implementation",
            "No thermal feedback, energy, area, full-service replay or cross-candidate conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P86 — Qwen3.5-9B完整Trace NoC/DRAM联合加性回灌", "",
        "日期：2026-12-04  ",
        "状态：缩小依赖图的全部NoC flow与全部物理DRAM请求已逐轮运行，并达到两类延迟映射的共同不动点。", "",
        "## 1. 为什么需要这个实验", "",
        "P85只闭合了全flow NoC重新注入。本轮加入真实Ramulator2全请求，验证两类后端延迟能否在同一事件调度中反复替换并收敛，同时避免将独立后端结果误称为请求级协同仿真。", "",
        "## 2. 配置与组合语义", "",
        "- 沿用P85两核四操作依赖图；每轮BookSim2覆盖全部"
        f"**{final['flow_count']} flows / {final['packet_count']} packets**。",
        f"- 每轮Ramulator2覆盖**{final['dram']['physical_flow_count']}条物理flow / {final['dram_request_count']} requests / {final['dram']['request_bytes']:,} bytes**。",
        "- 广播权重在DRAM只读一次，其DRAM额外延迟同时施加到两个P核leaf；私有读写按core/op分别记录。",
        "- 完成包络为`start + leaf occupancy + NoC extra + DRAM extra`；两类extra均相对当前理想完成时间计算并替换旧值。", "",
        "## 3. 结果", "",
        f"- 共**{len(iterations)}轮**（含最终验证轮）；makespan **{baseline['makespan_cycles']:,} → {final['makespan_cycles']:,} cycles（{document['cycle_change']:+,}）**。",
        "- 最终轮NoC与DRAM更新映射均等于输入映射；以不动点映射重放调度后，逐flow时序与makespan一致。",
        "- 每轮NoC packet、DRAM请求/bytes、NoC bytes与operation count守恒。", "",
        "| 轮次 | makespan cycles | NoC packets | DRAM requests | DRAM retry | 不动点 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in iterations:
        lines.append(
            f"| {row['iteration']} | {row['makespan_cycles']:,} | {row['packet_count']} | "
            f"{row['dram_request_count']} | {row['dram']['queue_retries']} | {row['fixed_point']} |"
        )
    lines += [
        "", "## 4. 边界与证据", "",
        "- 这是缩小完整trace的联合加性反馈，不是生产Qwen延迟、完整服务重放或候选排名。",
        "- BookSim2与Ramulator2从相同事件start独立运行；尚未建立请求级跨后端反压、读DRAM→NoC或写NoC→DRAM的逐拍依赖。",
        "- 地址仍为确定性私有布局，五通道独立模型不等于共享控制器/PHY；热反馈未闭合。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 每轮NoC/DRAM输入、完成与日志：`model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_joint_fixed_point/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_joint_fixed_point",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_fulltrace_joint_fixed_point.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "iterations": len(iterations),
        "noc_packets_per_iteration": final["packet_count"],
        "dram_requests_per_iteration": final["dram_request_count"],
        "baseline_cycles": baseline["makespan_cycles"],
        "fixed_point_cycles": final["makespan_cycles"],
        "fixed_point_noc_delays": document["fixed_point_noc_delays"],
        "fixed_point_dram_delays": document["fixed_point_dram_delays"],
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
