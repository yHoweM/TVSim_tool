"""P90: 2-KiB chunked causal backend pipeline versus P87 whole-flow barriers."""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import (
    WEIGHT_KINDS,
    schedule_global_gdn,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_causal_fixed_point import (
    _completion_by_flow,
    _run_dram,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import (
    _delay_rows,
    _export_flows,
    _graph,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract import endpoint_mesh
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P87 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_causal_fixed_point/qwen35_fulltrace_causal_fixed_point_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_chunked_causal_fixed_point/qwen35_chunked_causal_fixed_point_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p90_Qwen35_2KiB分块因果流水闭环_20261204.md"
WORK = OUTPUT.parent / "artifacts"
CHUNK_BYTES = 2048
MAX_ITERATIONS = 24


def _schedule(
    graph: list[dict[str, Any]], delays: dict[tuple[int, int], int]
) -> dict[str, Any]:
    return schedule_global_gdn(
        graph,
        core_count=2,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
        dram_arbitration="round_robin",
        sa_count=1,
        joint_completion_latency_by_core_op=delays,
        collect_trace=True,
    )


def _shared_read(graph: list[dict[str, Any]], flow: dict[str, Any]) -> bool:
    return flow["flow_type"] == "dram_read" and graph[flow["op_id"]]["kind"] in WEIGHT_KINDS


def _chunks(
    flows: list[dict[str, Any]], chunk_bytes: int = CHUNK_BYTES
) -> list[dict[str, Any]]:
    chunks = []
    for flow in flows:
        count = ceil(flow["bytes"] / chunk_bytes)
        for index in range(count):
            start = index * chunk_bytes
            size = min(chunk_bytes, flow["bytes"] - start)
            chunks.append({
                **flow,
                "flow_id": f"{flow['flow_id']}:c{index}",
                "original_flow_id": flow["flow_id"],
                "chunk_index": index,
                "chunk_offset_bytes": start,
                "bytes": size,
                "packet_count_256B": ceil(size / 256),
                "leaf_occupancy_cycles": ceil(size / 128),
            })
    return chunks


def _physical_read_chunks(
    graph: list[dict[str, Any]], chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    selected = []
    shared_seen = set()
    for chunk in chunks:
        if chunk["flow_type"] != "dram_read":
            continue
        if _shared_read(graph, chunk):
            key = (chunk["op_id"], chunk["chunk_index"])
            if key in shared_seen:
                continue
            shared_seen.add(key)
        selected.append(chunk)
    return selected


def main() -> None:
    p87 = json.loads(P87.read_text(encoding="utf-8"))
    graph = _graph()
    topology = endpoint_mesh(2, 1)
    network_path = WORK / "reduced_2p_chunked_anynet.net"
    WORK.mkdir(parents=True, exist_ok=True)
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    delays: dict[tuple[int, int], int] = {}
    iterations = []
    converged = False
    for iteration in range(MAX_ITERATIONS):
        event = _schedule(graph, delays)
        flows = _export_flows(graph, event)
        chunks = _chunks(flows)
        read_chunks = _physical_read_chunks(graph, chunks)
        write_chunks = [chunk for chunk in chunks if chunk["flow_type"] == "dram_write"]
        label = f"chunked_iter{iteration:02d}"
        read_dram = _run_dram(read_chunks, label, "read_dram", WORK)
        read_done = _completion_by_flow(read_dram)
        shared_done = {
            (chunk["op_id"], chunk["chunk_index"]): read_done[chunk["flow_id"]]
            for chunk in read_chunks if _shared_read(graph, chunk)
        }
        noc_starts = {}
        for chunk in chunks:
            if chunk["flow_type"] == "dram_read":
                noc_starts[chunk["flow_id"]] = (
                    shared_done[(chunk["op_id"], chunk["chunk_index"])]
                    if _shared_read(graph, chunk)
                    else read_done[chunk["flow_id"]]
                )
            else:
                noc_starts[chunk["flow_id"]] = chunk["start_cycle"]
        rows = [
            (
                noc_starts[chunk["flow_id"]], chunk["source"], chunk["destination"],
                chunk["packet_count_256B"], chunk["leaf_occupancy_cycles"], index,
            )
            for index, chunk in enumerate(chunks)
        ]
        sample_period = max(row[0] + row[4] for row in rows) + sum(row[3] for row in rows) + 1024
        booksim = _run_booksim(
            label, rows, network_path, sample_period,
            completion=True, work=WORK,
        )
        noc_completion_path = WORK / f"{label}_completions.csv"
        noc_completions = _completions(noc_completion_path)
        assert set(noc_completions) == set(range(len(chunks)))
        noc_done = {
            chunk["flow_id"]: noc_completions[index]["completion_cycle"]
            for index, chunk in enumerate(chunks)
        }
        causal_writes = []
        for chunk in write_chunks:
            delayed = dict(chunk)
            delayed["start_cycle"] = noc_done[chunk["flow_id"]]
            causal_writes.append(delayed)
        write_dram = _run_dram(causal_writes, label, "write_dram", WORK)
        write_done = _completion_by_flow(write_dram)

        updated: dict[tuple[int, int], int] = {}
        flow_results = []
        for flow in flows:
            related = [chunk for chunk in chunks if chunk["original_flow_id"] == flow["flow_id"]]
            key = (flow["core"], flow["op_id"])
            ideal = flow["start_cycle"] + flow["leaf_occupancy_cycles"]
            assert flow["finish_cycle"] == ideal + delays.get(key, 0)
            if flow["flow_type"] == "dram_read":
                final_completion = max(noc_done[chunk["flow_id"]] for chunk in related)
            else:
                final_completion = max(write_done[chunk["flow_id"]] for chunk in related)
            extra = final_completion - ideal
            assert extra >= 0
            if extra:
                updated[key] = extra
            flow_results.append({
                "flow_id": flow["flow_id"],
                "core": flow["core"],
                "op_id": flow["op_id"],
                "flow_type": flow["flow_type"],
                "chunk_count": len(related),
                "event_start_cycle": flow["start_cycle"],
                "event_ideal_finish_cycle": ideal,
                "previous_joint_delay_cycles": delays.get(key, 0),
                "chunked_final_completion_cycle": final_completion,
                "updated_joint_delay_cycles": extra,
            })
        chunk_results = []
        for index, chunk in enumerate(chunks):
            completion = noc_completions[index]
            assert completion["accepted_packets"] == chunk["packet_count_256B"]
            assert completion["first_injection_cycle"] >= noc_starts[chunk["flow_id"]]
            chunk_results.append({
                "chunk_id": chunk["flow_id"],
                "original_flow_id": chunk["original_flow_id"],
                "chunk_index": chunk["chunk_index"],
                "flow_type": chunk["flow_type"],
                "event_start_cycle": chunk["start_cycle"],
                "noc_scheduled_start_cycle": noc_starts[chunk["flow_id"]],
                "noc_first_injection_cycle": completion["first_injection_cycle"],
                "noc_completion_cycle": noc_done[chunk["flow_id"]],
                "dram_completion_cycle": (
                    write_done[chunk["flow_id"]] if chunk["flow_type"] == "dram_write"
                    else noc_starts[chunk["flow_id"]]
                ),
            })
        converged = updated == delays
        if converged:
            replay = _schedule(graph, updated)
            assert _export_flows(graph, replay) == flows
            assert replay["makespan_cycles_per_gdn_layer"] == event["makespan_cycles_per_gdn_layer"]
        booksim.update({
            "completion_file": str(noc_completion_path.relative_to(ROOT)),
            "completion_sha256": hashlib.sha256(noc_completion_path.read_bytes()).hexdigest(),
        })
        iterations.append({
            "iteration": iteration,
            "input_joint_delays": _delay_rows(delays),
            "updated_joint_delays": _delay_rows(updated),
            "makespan_cycles": event["makespan_cycles_per_gdn_layer"],
            "flow_count": len(flows),
            "chunk_flow_count": len(chunks),
            "packet_count": sum(chunk["packet_count_256B"] for chunk in chunks),
            "noc_leaf_bytes": event["noc_leaf_bytes"],
            "dram_total_bytes": event["dram_total_bytes"],
            "dram_request_count": read_dram["request_count"] + write_dram["request_count"],
            "operation_count": event["operation_count"],
            "flows": flows,
            "flow_results": flow_results,
            "chunk_results": chunk_results,
            "booksim": booksim,
            "read_dram": read_dram,
            "write_dram": write_dram,
            "fixed_point": converged,
        })
        if converged:
            break
        delays = updated
    if not converged:
        raise RuntimeError(f"chunked causal replay did not converge in {MAX_ITERATIONS} iterations")

    baseline = iterations[0]
    final = iterations[-1]
    document = {
        "schema": "tvsim.qwen35_chunked_causal_fixed_point.v1",
        "scope": {
            "status": "all reduced-graph transfers are split into independent 2-KiB causal chunks and iterated to a combined-delay fixed point",
            "read_dependency": "each DRAM read chunk completes before its corresponding NoC chunk starts",
            "write_dependency": "each NoC write chunk completes before its corresponding DRAM write requests start",
            "aggregation": "each original core/op completion is the last chunk completion; joint extra = final chunk completion - original ideal finish",
            "comparison": "same graph and backend configuration as P87 whole-flow barriers; only chunk granularity and combined-delay representation differ",
            "coverage": "2-KiB chunk pipeline on the reduced graph only; not beat-level RTL, production Qwen3.5-9B, full service or candidate ranking",
        },
        "input_sha256": {"P87": hashlib.sha256(P87.read_bytes()).hexdigest()},
        "network": topology,
        "network_file": str(network_path.relative_to(ROOT)),
        "chunk_bytes": CHUNK_BYTES,
        "flow_count": final["flow_count"],
        "chunk_flow_count": final["chunk_flow_count"],
        "packet_count": final["packet_count"],
        "dram_read_chunk_count": final["read_dram"]["flow_count"],
        "dram_write_chunk_count": final["write_dram"]["flow_count"],
        "dram_read_requests": final["read_dram"]["request_count"],
        "dram_write_requests": final["write_dram"]["request_count"],
        "dram_request_count": final["dram_request_count"],
        "baseline_cycles": baseline["makespan_cycles"],
        "fixed_point_cycles": final["makespan_cycles"],
        "cycle_change": final["makespan_cycles"] - baseline["makespan_cycles"],
        "p87_whole_flow_cycles": p87["fixed_point_cycles"],
        "cycle_change_vs_p87": final["makespan_cycles"] - p87["fixed_point_cycles"],
        "iterations": iterations,
        "fixed_point_joint_delays": _delay_rows(delays),
        "fixed_point_event_replay_verified": True,
        "limitations": [
            "Fixed 2-KiB chunks permit more overlap than whole-flow barriers but remain coarser than beat-level or request-level streaming",
            "The reduced graph does not establish production Qwen latency, full-service replay or candidate ranking",
            "The packed address layout and five independent channel models are not a final tensor map or shared controller/PHY implementation",
            "No thermal feedback, energy, area or measured-power conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P90 — Qwen3.5-9B 2KiB分块因果流水闭环", "",
        "日期：2026-12-04  ",
        "状态：缩小图全部传输已按2 KiB分块建立方向正确的因果流水，并达到组合延迟不动点。", "",
        "## 1. 为什么需要这个实验", "",
        "P87必须等待整条flow完成才进入下一阶段，可能过度串行化。本轮只细化因果粒度，保持图、流量和后端配置不变，检验可分块重叠对不动点的影响。", "",
        "## 2. 配置", "",
        f"- 每个原始flow按**{CHUNK_BYTES} bytes / 8 packets / 64个32-B请求**分块；不足整块时保留实际尾部。",
        "- 读：每个DRAM读chunk完成后启动对应NoC chunk；写：每个NoC chunk完成后发出对应DRAM写请求。",
        f"- 每轮覆盖**{final['flow_count']}原始flows → {final['chunk_flow_count']} NoC chunks / {final['packet_count']} packets**。",
        f"- DRAM每轮**{final['read_dram']['flow_count']}读chunks / {final['write_dram']['flow_count']}写chunks**，请求总数仍为**{final['dram_request_count']}**。",
        "- 原始core/op以最后chunk完成时间作为完成点，通过新增组合延迟接口回灌。", "",
        "## 3. 结果", "",
        f"- 共**{len(iterations)}轮**；makespan **{baseline['makespan_cycles']:,} → {final['makespan_cycles']:,} cycles（{document['cycle_change']:+,}）**。",
        f"- P87整flow不动点为**{p87['fixed_point_cycles']:,} cycles**；P90与其差值**{document['cycle_change_vs_p87']:+,} cycles**。",
        "- 最终轮组合延迟映射不动，调度重放保持逐flow时序；总packet、DRAM请求和bytes不因分块改变。", "",
        "| 轮次 | makespan cycles | NoC chunks | packets | DRAM requests | 不动点 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in iterations:
        lines.append(
            f"| {row['iteration']} | {row['makespan_cycles']:,} | {row['chunk_flow_count']} | "
            f"{row['packet_count']} | {row['dram_request_count']} | {row['fixed_point']} |"
        )
    lines += [
        "", "## 4. 边界与证据", "",
        "- 2 KiB分块允许更多重叠，但仍不是逐请求或逐拍流式耦合；差值只在同图同后端配置下解释。",
        "- 缩小图不产生生产Qwen延迟、完整服务或候选排名；地址、共享控制器/PHY和热反馈未闭合。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 每轮分块trace与读写DRAM工件：`model_validation/evidence/tvsim2_qwen35/qwen35_chunked_causal_fixed_point/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_chunked_causal_fixed_point",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_chunked_causal_fixed_point.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "iterations": len(iterations),
        "chunk_flows": final["chunk_flow_count"],
        "packets": final["packet_count"],
        "dram_requests": final["dram_request_count"],
        "fixed_point_cycles": final["makespan_cycles"],
        "p87_whole_flow_cycles": p87["fixed_point_cycles"],
        "cycle_change_vs_p87": document["cycle_change_vs_p87"],
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
