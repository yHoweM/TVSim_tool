"""Reusable fixed-size chunked causal backend replay."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim
from model_validation.runners.tvsim2_qwen35.run_qwen35_chunked_causal_fixed_point import (
    _chunks,
    _physical_read_chunks,
    _schedule,
    _shared_read,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_causal_fixed_point import (
    _completion_by_flow,
    _run_dram,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import (
    _delay_rows,
    _export_flows,
)

ROOT = Path(__file__).resolve().parents[3]


def run_chunked_causal_replay(
    graph: list[dict[str, Any]],
    chunk_bytes: int,
    work: Path,
    network_path: Path,
    topology: dict[str, Any],
    max_iterations: int = 24,
) -> dict[str, Any]:
    if chunk_bytes < 256 or chunk_bytes % 256:
        raise ValueError("chunk size must be a positive multiple of 256 bytes")
    work.mkdir(parents=True, exist_ok=True)
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    delays: dict[tuple[int, int], int] = {}
    iterations = []
    converged = False
    for iteration in range(max_iterations):
        event = _schedule(graph, delays)
        flows = _export_flows(graph, event)
        chunks = _chunks(flows, chunk_bytes)
        read_chunks = _physical_read_chunks(graph, chunks)
        write_chunks = [chunk for chunk in chunks if chunk["flow_type"] == "dram_write"]
        label = f"chunked_iter{iteration:02d}"
        read_dram = _run_dram(read_chunks, label, "read_dram", work)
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
            completion=True, work=work,
        )
        noc_completion_path = work / f"{label}_completions.csv"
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
        write_dram = _run_dram(causal_writes, label, "write_dram", work)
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
        raise RuntimeError(f"chunked causal replay did not converge in {max_iterations} iterations")
    final = iterations[-1]
    return {
        "chunk_bytes": chunk_bytes,
        "baseline_cycles": iterations[0]["makespan_cycles"],
        "fixed_point_cycles": final["makespan_cycles"],
        "cycle_change": final["makespan_cycles"] - iterations[0]["makespan_cycles"],
        "flow_count": final["flow_count"],
        "chunk_flow_count": final["chunk_flow_count"],
        "packet_count": final["packet_count"],
        "dram_read_chunk_count": final["read_dram"]["flow_count"],
        "dram_write_chunk_count": final["write_dram"]["flow_count"],
        "dram_request_count": final["dram_request_count"],
        "iterations": iterations,
        "fixed_point_joint_delays": _delay_rows(delays),
        "fixed_point_event_replay_verified": True,
    }
