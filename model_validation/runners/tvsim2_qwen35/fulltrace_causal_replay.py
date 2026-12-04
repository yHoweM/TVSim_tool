"""Reusable direction-correct whole-flow causal backend replay."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import WEIGHT_KINDS
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_causal_fixed_point import (
    _completion_by_flow,
    _run_dram,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_joint_fixed_point import _schedule
from model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point import (
    _delay_rows,
    _export_flows,
)

ROOT = Path(__file__).resolve().parents[3]


def _shared_read(graph: list[dict[str, Any]], flow: dict[str, Any]) -> bool:
    op = graph[flow["op_id"]]
    return flow["flow_type"] == "dram_read" and op["kind"] in WEIGHT_KINDS


def _physical_flows(
    graph: list[dict[str, Any]], flows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    selected = []
    shared_seen = set()
    for flow in flows:
        if _shared_read(graph, flow):
            if flow["op_id"] in shared_seen:
                continue
            shared_seen.add(flow["op_id"])
        selected.append(flow)
    return selected


def run_causal_replay(
    graph: list[dict[str, Any]],
    work: Path,
    network_path: Path,
    topology: dict[str, Any],
    max_iterations: int = 8,
) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    noc_delays: dict[tuple[int, int], int] = {}
    dram_delays: dict[tuple[int, int], int] = {}
    iterations = []
    converged = False
    for iteration in range(max_iterations):
        event = _schedule(graph, noc_delays, dram_delays)
        flows = _export_flows(graph, event)
        physical = _physical_flows(graph, flows)
        assert sum(flow["bytes"] for flow in physical) == event["dram_total_bytes"]
        reads = [flow for flow in physical if flow["flow_type"] == "dram_read"]
        writes = [flow for flow in flows if flow["flow_type"] == "dram_write"]
        label = f"causal_iter{iteration:02d}"

        read_dram = _run_dram(reads, label, "read_dram", work)
        read_done = _completion_by_flow(read_dram)
        shared_read_done = {
            flow["op_id"]: read_done[flow["flow_id"]]
            for flow in reads if _shared_read(graph, flow)
        }
        noc_starts = {}
        for flow in flows:
            if flow["flow_type"] == "dram_read":
                noc_starts[flow["flow_id"]] = (
                    shared_read_done[flow["op_id"]]
                    if _shared_read(graph, flow)
                    else read_done[flow["flow_id"]]
                )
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
            completion=True, work=work,
        )
        noc_completion_path = work / f"{label}_completions.csv"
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
        write_dram = _run_dram(causal_writes, label, "write_dram", work)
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
                    if _shared_read(graph, flow)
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
            "dram_physical_flow_count": len(physical),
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
        raise RuntimeError(f"causal replay did not converge in {max_iterations} iterations")
    return {
        "baseline_cycles": iterations[0]["makespan_cycles"],
        "fixed_point_cycles": iterations[-1]["makespan_cycles"],
        "cycle_change": iterations[-1]["makespan_cycles"] - iterations[0]["makespan_cycles"],
        "iterations": iterations,
        "fixed_point_noc_delays": _delay_rows(noc_delays),
        "fixed_point_dram_delays": _delay_rows(dram_delays),
        "fixed_point_event_replay_verified": True,
    }
