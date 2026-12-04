"""P85: all-flow BookSim2 reinjection to a fixed point on a reduced event graph."""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim
from model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract import endpoint_mesh
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P84 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p8_ponly_evaluation/qwen35_p8_ponly_evaluation_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_noc_fixed_point/qwen35_fulltrace_noc_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p85_Qwen35_完整TraceNoC迭代闭环_20261204.md"
WORK = OUTPUT.parent / "artifacts"
CORE_COUNT = 2
D_CORES = 1
MAX_ITERATIONS = 8


def _graph() -> list[dict[str, Any]]:
    specifications = [
        (0, "Stage0_XLoad", "x_load", "dma", 16, "read", ()),
        (1, "Stage1_SharedWeight", "input_projection", "sa", 32, "read", (0,)),
        (2, "Stage2_XStore", "x_store", "dma", 16, "write", (1,)),
        (3, "Stage3_XLoad", "x_load", "dma", 16, "read", (2,)),
    ]
    graph = []
    for op_id, name, kind, engine, kib, direction, deps in specifications:
        graph.append({
            "id": op_id,
            "name": name,
            "kind": kind,
            "engine": engine,
            "duration": 1,
            "deps": list(deps),
            "succs": [],
            "external": True,
            "external_transfer_kib": kib,
            "external_direction": direction,
            "weight_consumer_bytes_per_cycle": 128,
        })
    for op in graph:
        for dep in op["deps"]:
            graph[dep]["succs"].append(op["id"])
    return graph


def _schedule(
    graph: list[dict[str, Any]], delays: dict[tuple[int, int], int]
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
        noc_completion_latency_by_core_op=delays,
        collect_trace=True,
    )


def _export_flows(graph: list[dict[str, Any]], event: dict[str, Any]) -> list[dict[str, Any]]:
    mc = CORE_COUNT + D_CORES + 1
    starts = [row for row in event["trace_events"] if row["event"] == "start"]
    finishes = {
        (row["core"], row["op_id"]): row
        for row in event["trace_events"]
        if row["event"] == "finish"
    }
    flows = []
    for start in starts:
        if not start["external_bytes"]:
            continue
        op = graph[start["op_id"]]
        core = start["core"]
        is_write = op.get("external_direction", "read") == "write"
        size = start["external_bytes"]
        flows.append({
            "flow_id": f"f{len(flows):08d}",
            "op_id": op["id"],
            "op_name": op["name"],
            "core": core,
            "flow_type": "dram_write" if is_write else "dram_read",
            "source": core if is_write else mc,
            "destination": mc if is_write else core,
            "bytes": size,
            "packet_count_256B": ceil(size / 256),
            "start_cycle": start["cycle"],
            "finish_cycle": finishes[(core, op["id"])]["cycle"],
            "leaf_occupancy_cycles": start["leaf_occupancy_cycles"],
        })
    assert sum(row["bytes"] for row in flows) == event["noc_leaf_bytes"]
    return flows


def _updated_delays(
    flows: list[dict[str, Any]],
    completions: dict[int, dict[str, int]],
    previous: dict[tuple[int, int], int],
) -> tuple[dict[tuple[int, int], int], list[dict[str, Any]]]:
    updated: dict[tuple[int, int], int] = {}
    results = []
    for index, flow in enumerate(flows):
        completion = completions[index]
        assert completion["expected_packets"] == flow["packet_count_256B"]
        assert completion["accepted_packets"] == flow["packet_count_256B"]
        assert completion["first_injection_cycle"] >= flow["start_cycle"]
        key = (flow["core"], flow["op_id"])
        old_delay = previous.get(key, 0)
        ideal_finish = flow["start_cycle"] + flow["leaf_occupancy_cycles"]
        assert flow["finish_cycle"] == ideal_finish + old_delay
        extra = max(0, completion["completion_cycle"] - ideal_finish)
        if extra:
            updated[key] = extra
        results.append({
            "flow_id": flow["flow_id"],
            "core": flow["core"],
            "op_id": flow["op_id"],
            "flow_type": flow["flow_type"],
            "packets": flow["packet_count_256B"],
            "start_cycle": flow["start_cycle"],
            "booksim_first_injection_cycle": completion["first_injection_cycle"],
            "ideal_finish_cycle": ideal_finish,
            "previous_extra_delay_cycles": old_delay,
            "booksim_completion_cycle": completion["completion_cycle"],
            "updated_extra_delay_cycles": extra,
        })
    return updated, results


def _delay_rows(delays: dict[tuple[int, int], int]) -> list[dict[str, int]]:
    return [
        {"core": core, "op_id": op_id, "delay_cycles": delay}
        for (core, op_id), delay in sorted(delays.items())
    ]


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p84 = json.loads(P84.read_text(encoding="utf-8"))
    production_flow_path = ROOT / p84["flow_file"]
    production_packets = sum(
        json.loads(line)["packet_count_256B"]
        for line in production_flow_path.read_text(encoding="utf-8").splitlines()
    )
    graph = _graph()
    topology = endpoint_mesh(CORE_COUNT, D_CORES)
    network_path = WORK / "reduced_2p_anynet.net"
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    delays: dict[tuple[int, int], int] = {}
    iterations = []
    converged = False
    for iteration in range(MAX_ITERATIONS):
        event = _schedule(graph, delays)
        flows = _export_flows(graph, event)
        rows = [
            (
                flow["start_cycle"], flow["source"], flow["destination"],
                flow["packet_count_256B"], flow["leaf_occupancy_cycles"], index,
            )
            for index, flow in enumerate(flows)
        ]
        sample_period = max(row[0] + row[4] for row in rows) + sum(row[3] for row in rows) + 1024
        label = f"fulltrace_iter{iteration:02d}"
        booksim = _run_booksim(
            label, rows, network_path, sample_period,
            completion=True, work=WORK,
        )
        completion_path = WORK / f"{label}_completions.csv"
        completions = _completions(completion_path)
        assert set(completions) == set(range(len(flows)))
        updated, flow_results = _updated_delays(flows, completions, delays)
        converged = updated == delays
        if converged:
            replay = _schedule(graph, updated)
            assert _export_flows(graph, replay) == flows
            assert replay["makespan_cycles_per_gdn_layer"] == event["makespan_cycles_per_gdn_layer"]
        booksim.update({
            "completion_file": str(completion_path.relative_to(ROOT)),
            "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        })
        iterations.append({
            "iteration": iteration,
            "input_delays": _delay_rows(delays),
            "updated_delays": _delay_rows(updated),
            "makespan_cycles": event["makespan_cycles_per_gdn_layer"],
            "flow_count": len(flows),
            "packet_count": sum(flow["packet_count_256B"] for flow in flows),
            "noc_leaf_bytes": event["noc_leaf_bytes"],
            "dram_total_bytes": event["dram_total_bytes"],
            "operation_count": event["operation_count"],
            "flows": flows,
            "flow_results": flow_results,
            "booksim": booksim,
            "fixed_point": converged,
        })
        if converged:
            break
        delays = updated
    if not converged:
        raise RuntimeError(f"full-trace NoC feedback did not converge in {MAX_ITERATIONS} iterations")

    baseline = iterations[0]
    final = iterations[-1]
    document = {
        "schema": "tvsim.qwen35_fulltrace_noc_fixed_point.v1",
        "scope": {
            "status": "all flows of a reduced four-operation dependency graph are reinjected until the NoC delay map reaches a fixed point",
            "graph": "two P cores; XLoad -> broadcast input_projection -> XStore -> XLoad; every operation executes on both cores",
            "backend": "real paced BookSim2 over a four-node anynet with 256-B single-flit packets",
            "coverage": "full trace of this reduced graph only; not the production Qwen3.5-9B trace, DRAM co-simulation, service replay or candidate ranking",
            "update_rule": "new_extra = max(0, BookSim completion - (current start + leaf occupancy)); replace rather than accumulate the previous extra delay",
        },
        "input_sha256": {
            "P84": hashlib.sha256(P84.read_bytes()).hexdigest(),
            "P84_flows": hashlib.sha256(production_flow_path.read_bytes()).hexdigest(),
        },
        "network": topology,
        "network_file": str(network_path.relative_to(ROOT)),
        "production_context": {
            "flow_count": p84["full_event_flow_count"],
            "packet_count": production_packets,
            "baseline_cycles": p84["baseline_cycles"],
            "status": "not simulated in P85",
        },
        "reduced_trace": {
            "operations_per_core": len(graph),
            "flow_count": final["flow_count"],
            "packet_count": final["packet_count"],
            "noc_leaf_bytes": final["noc_leaf_bytes"],
            "flow_types": sorted({flow["flow_type"] for flow in final["flows"]}),
            "broadcast_flow_count": sum(
                flow["op_name"] == "Stage1_SharedWeight" for flow in final["flows"]
            ),
        },
        "baseline_cycles": baseline["makespan_cycles"],
        "fixed_point_cycles": final["makespan_cycles"],
        "cycle_change": final["makespan_cycles"] - baseline["makespan_cycles"],
        "iterations": iterations,
        "fixed_point_delays": _delay_rows(delays),
        "fixed_point_event_replay_verified": True,
        "limitations": [
            "The reduced graph validates complete-trace reinjection and fixed-point mechanics, not production-scale latency",
            "Only NoC completion delays are iterated; Ramulator2 and simultaneous NoC/DRAM backpressure remain open",
            "BookSim2 uses a paced packet envelope and one 256-B flit per packet rather than beat-level RTL coupling",
            "No thermal, energy, area, sustained-service or cross-candidate conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P85 — Qwen3.5-9B完整Trace NoC迭代闭环机制验证", "",
        "日期：2026-12-04  ",
        "状态：缩小依赖图的全部flow已完成真实BookSim2逐轮回灌，并达到延迟映射与逐flow时序不动点。", "",
        "## 1. 为什么需要这个实验", "",
        "P84生产锚点包含"
        f"**{p84['full_event_flow_count']:,} flows / {production_packets:,} packets**，当前仅有前缀一次性回灌。"
        "本轮先闭合完整trace重新注入和延迟替换机制，避免把生产规模成本或一次性灵敏度误写成闭环。", "",
        "## 2. 配置与完整覆盖", "",
        "- 两个P核执行`XLoad → broadcast input_projection → XStore → XLoad`；四个操作均带外部传输。",
        f"- 每轮覆盖全部**{final['flow_count']} flows / {final['packet_count']} packets / {final['noc_leaf_bytes']:,} bytes**，含广播读、普通读和写。",
        "- 网络为四节点anynet；BookSim2使用真实六列 paced trace、逐flow完成CSV和256-B单flit packet。",
        "- 新延迟按当前start与leaf occupancy重新计算并替换旧值，不累加历史延迟。", "",
        "## 3. 结果", "",
        f"- 共**{len(iterations)}轮**（含最终不动点验证轮）；makespan **{baseline['makespan_cycles']:,} → {final['makespan_cycles']:,} cycles（{document['cycle_change']:+,}）**。",
        "- 最终轮更新后的延迟映射与输入完全一致；以该映射重放调度后，逐flow start/finish与makespan保持一致。",
        "- 每轮注入/接收packet数守恒，DRAM bytes、NoC bytes与operation count不因反馈改变。", "",
        "| 轮次 | makespan cycles | flows | packets | 非零延迟数 | 不动点 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in iterations:
        lines.append(
            f"| {row['iteration']} | {row['makespan_cycles']:,} | {row['flow_count']} | "
            f"{row['packet_count']} | {len(row['updated_delays'])} | {row['fixed_point']} |"
        )
    lines += [
        "", "## 4. 边界与证据", "",
        "- 这是缩小依赖图的全trace NoC闭环，不是生产Qwen延迟、完整服务重放或候选排名。",
        "- Ramulator2、NoC/DRAM同时反压、热反馈和beat级RTL耦合仍未闭合。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 每轮trace、配置、完成CSV与日志：`model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_noc_fixed_point/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_fulltrace_noc_fixed_point.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "iterations": len(iterations),
        "flows": final["flow_count"],
        "packets_per_iteration": final["packet_count"],
        "baseline_cycles": baseline["makespan_cycles"],
        "fixed_point_cycles": final["makespan_cycles"],
        "fixed_point_delays": document["fixed_point_delays"],
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
