"""Bound shared raw-QK tiles and measure recurrence-schedule backpressure."""
from __future__ import annotations

import heapq
import json
from pathlib import Path
from typing import Any

from tvsim_core.targets.qwen35 import (
    GDN_LAYERS,
    Qwen35PrefillConfig,
    audit_prefill_gdn_chunk64_rebaseline,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule import (
    build_recurrence_graph,
)

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_qk_buffer_backpressure/"
    "qwen35_gdn_qk_buffer_backpressure_v1.json"
)
QK_TILE_KIB = 16  # 64x64 FP32 raw QK^T tile


def _is_qk_buffer_blocked(
    op_id: int, ops: list[dict[str, Any]], used: int, capacity: int
) -> bool:
    return ops[op_id]["kind"] == "qk" and used >= capacity


def schedule_bounded_qk(
    ops: list[dict[str, Any]], qk_capacity_tiles: int
) -> dict[str, Any]:
    """FIFO schedule with output credits for shared QK tiles only.

    A QK credit is reserved when the SA operation is issued and returned after
    both value-head A-decay consumers finish. All other intermediate storage is
    intentionally unbounded in this first isolation experiment.
    """
    if qk_capacity_tiles < 1:
        raise ValueError("at least one QK tile credit is required")

    indegree = [len(op["deps"]) for op in ops]
    ready: dict[str, list[tuple[int, int]]] = {"sa": [], "vec": []}
    for op_id, degree in enumerate(indegree):
        if degree == 0:
            heapq.heappush(ready[ops[op_id]["engine"]], (op_id, op_id))

    qk_consumers: dict[int, int] = {}
    for op in ops:
        if op["kind"] == "a_decay":
            qk_deps = [dep for dep in op["deps"] if ops[dep]["kind"] == "qk"]
            if len(qk_deps) != 1:
                raise RuntimeError(f"expected one QK dependency for {op['name']}")
            qk_consumers[qk_deps[0]] = qk_consumers.get(qk_deps[0], 0) + 1

    remaining_qk_consumers = dict(qk_consumers)
    started: set[int] = set()
    done: set[int] = set()
    running: dict[str, tuple[int, int]] = {}
    busy = {"sa": 0, "vec": 0}
    buffer_stall = {"sa": 0, "vec": 0}
    time = 0
    qk_used = 0
    qk_peak = 0

    def dispatch(engine: str) -> tuple[bool, bool]:
        """Issue the oldest eligible task; return (issued, credit_blocked)."""
        nonlocal qk_used, qk_peak
        heap = ready[engine]
        skipped: list[tuple[int, int]] = []
        selected: int | None = None
        saw_credit_block = False
        while heap:
            item = heapq.heappop(heap)
            op_id = item[1]
            if op_id in started:
                continue
            if _is_qk_buffer_blocked(op_id, ops, qk_used, qk_capacity_tiles):
                skipped.append(item)
                saw_credit_block = True
                continue
            selected = op_id
            break
        for item in skipped:
            heapq.heappush(heap, item)
        if selected is None:
            return False, saw_credit_block

        started.add(selected)
        op = ops[selected]
        if op["kind"] == "qk":
            qk_used += 1
            qk_peak = max(qk_peak, qk_used)
        running[engine] = (time + op["duration"], selected)
        busy[engine] += op["duration"]
        return True, False

    while len(done) < len(ops):
        blocked_now = {"sa": False, "vec": False}
        for engine in ("sa", "vec"):
            if engine in running:
                continue
            issued, credit_blocked = dispatch(engine)
            blocked_now[engine] = not issued and credit_blocked

        if not running:
            raise RuntimeError(
                f"deadlock at cycle {time}; QK credits {qk_used}/{qk_capacity_tiles}"
            )
        next_time = min(end for end, _ in running.values())
        delta = next_time - time
        for engine in ("sa", "vec"):
            if engine not in running and blocked_now[engine]:
                buffer_stall[engine] += delta
        time = next_time

        completed = [
            (engine, op_id)
            for engine, (end, op_id) in running.items()
            if end == time
        ]
        for engine, op_id in completed:
            del running[engine]
            done.add(op_id)
            op = ops[op_id]
            if op["kind"] == "a_decay":
                qk_dep = next(dep for dep in op["deps"] if ops[dep]["kind"] == "qk")
                remaining_qk_consumers[qk_dep] -= 1
                if remaining_qk_consumers[qk_dep] == 0:
                    qk_used -= 1
        for _, op_id in completed:
            for succ in ops[op_id]["succs"]:
                indegree[succ] -= 1
                if indegree[succ] == 0:
                    heapq.heappush(ready[ops[succ]["engine"]], (succ, succ))

    return {
        "makespan_cycles_per_gdn_layer": time,
        "sa_busy_cycles_per_gdn_layer": busy["sa"],
        "vector_busy_cycles_per_gdn_layer": busy["vec"],
        "sa_buffer_backpressure_cycles_per_gdn_layer": buffer_stall["sa"],
        "vector_buffer_backpressure_cycles_per_gdn_layer": buffer_stall["vec"],
        "sa_dependency_idle_cycles_per_gdn_layer": (
            time - busy["sa"] - buffer_stall["sa"]
        ),
        "vector_dependency_idle_cycles_per_gdn_layer": (
            time - busy["vec"] - buffer_stall["vec"]
        ),
        "sa_utilization": busy["sa"] / time,
        "vector_utilization": busy["vec"] / time,
        "qk_buffer_capacity_tiles": qk_capacity_tiles,
        "qk_buffer_capacity_kib": qk_capacity_tiles * QK_TILE_KIB,
        "qk_buffer_peak_tiles": qk_peak,
        "qk_buffer_peak_kib": qk_peak * QK_TILE_KIB,
        "operation_count": len(ops),
    }


def main() -> None:
    p24 = audit_prefill_gdn_chunk64_rebaseline(
        Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    )
    old_recurrent_sa_cycles_per_layer = 8 * 32 * 2 * 1716
    rows: list[dict[str, Any]] = []
    for lanes in (128, 256, 512):
        graph = build_recurrence_graph(lanes, row_latency=2)
        for capacity in (1, 2, 4, 8, 16, 32, 256):
            row = schedule_bounded_qk(graph, capacity)
            full_prefill_cycles = row["makespan_cycles_per_gdn_layer"] * GDN_LAYERS
            partial_cycles = (
                p24["macro_cycles"]["total"]
                - old_recurrent_sa_cycles_per_layer * GDN_LAYERS
                + full_prefill_cycles
            )
            rows.append(
                {
                    "fp32_vector_lanes_per_cycle": lanes,
                    **row,
                    "p24_replaced_partial_path_cycles": partial_cycles,
                    "p24_replaced_partial_path_time_s": partial_cycles / 500_000_000,
                }
            )

    result = {
        "schema": "tvsim.qwen35_gdn_qk_buffer_backpressure.v1",
        "scope": {
            "one_p_core": True,
            "one_gdn_layer_16_chunks_32_value_heads": True,
            "one_sa_one_fp32_vector_resource": True,
            "qk_shared_per_key_head_chunk": True,
            "qk_tile_shape": "64x64 FP32",
            "qk_tile_kib": QK_TILE_KIB,
            "qk_credit_lifetime": "from SA issue until both paired A-decay vector consumers finish",
            "other_intermediate_buffers": "unbounded; isolated first backpressure experiment",
            "inputs_ready_at_cycle_zero": True,
            "p24_partial_baseline_s": p24["ttft_macro_s"],
            "included": [
                "P27 recurrence DAG service times and per-head chunk state dependencies",
                "finite shared raw-QK output credits",
                "SA wavefront proxy and FP32 vector service proxy",
            ],
            "excluded": [
                "finite buffers for T, solved K/V, Vnew, state, and other intermediates",
                "SRAM bank ports and conflict timing",
                "projection, SFU, NoC/DRAM, normalization, output projection, FFN, and thermal limits",
                "FP32 SA implementation and numerical validation of mixed precision",
            ],
        },
        "scheduler": {
            "policy": "oldest-ready FIFO among operations with available QK output credit",
            "qk_credit_rule": "reserve one tile at QK issue; release after both paired A-decay operations complete",
            "vector_lane_cases": [128, 256, 512],
            "qk_buffer_tile_cases": [1, 2, 4, 8, 16, 32, 256],
            "qk_tile_bytes": 16 * 1024,
        },
        "results": rows,
        "limitations": [
            "This is a single-GDN-layer recurrence event graph, not full-model cycle timing.",
            "Only raw QK storage is bounded; other intermediates remain unbounded, so results are optimistic for the same schedule.",
            "The P24 replacement path serializes this recurrence against surrounding layer work and is only a partial TTFT estimate.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(
            f"lanes={row['fp32_vector_lanes_per_cycle']:3d} "
            f"QK={row['qk_buffer_capacity_tiles']:3d} tiles "
            f"layer={row['makespan_cycles_per_gdn_layer']:9d} cycles "
            f"SA_backpressure={row['sa_buffer_backpressure_cycles_per_gdn_layer']:8d} "
            f"partial={row['p24_replaced_partial_path_time_s']:.6f} s"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
