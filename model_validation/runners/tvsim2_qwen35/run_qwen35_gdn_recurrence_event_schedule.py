"""Schedule a c=64 GDN recurrence subgraph on one SA and one FP32 vector pipe."""
from __future__ import annotations

import heapq
import json
from math import ceil
from pathlib import Path
from typing import Any

from tvsim_core.targets.qwen35 import (
    GDN_LAYERS,
    Qwen35PrefillConfig,
    audit_prefill_gdn_chunk64_rebaseline,
)

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_recurrence_event_schedule/"
    "qwen35_gdn_recurrence_event_schedule_v1.json"
)


def build_recurrence_graph(vector_lanes: int, row_latency: int) -> list[dict[str, Any]]:
    chunk_count = 16  # 1024 tokens / 64
    key_heads = 16
    value_heads = 32
    ops: list[dict[str, Any]] = []
    qk_ids: dict[tuple[int, int], int] = {}
    job_ops: dict[tuple[int, int], dict[str, int]] = {}

    def add(name: str, engine: str, duration: int, kind: str, deps: tuple[int, ...] = ()) -> int:
        op_id = len(ops)
        ops.append(
            {
                "id": op_id,
                "name": name,
                "engine": engine,
                "duration": max(1, duration),
                "kind": kind,
                "deps": set(deps),
                "succs": [],
            }
        )
        return op_id

    # One raw QK^T per key-head/chunk, shared by its two value heads.
    for chunk in range(chunk_count):
        for key_head in range(key_heads):
            qk_ids[(key_head, chunk)] = add(
                f"QK_g{key_head}_c{chunk}", "sa", 254, "qk"
            )

    state_ready: dict[int, int | None] = {head: None for head in range(value_heads)}
    for chunk in range(chunk_count):
        for head in range(value_heads):
            key_head = head // 2
            prev_state = state_ready[head]
            job: dict[str, int] = {}

            job["kv_scale"] = add(
                f"KVscale_h{head}_c{chunk}",
                "vec",
                ceil(2 * 64 * 128 / vector_lanes),
                "kv_scale",
            )
            job["t_gemm"] = add(
                f"Tgemm_h{head}_c{chunk}",
                "sa",
                254,
                "t_gemm",
                (job["kv_scale"],),
            )
            job["t_decay"] = add(
                f"Tdecay_h{head}_c{chunk}",
                "vec",
                ceil(64 * 64 / vector_lanes),
                "t_decay",
                (job["t_gemm"],),
            )
            job["decayed_kbeta"] = add(
                f"KbetaDecay_h{head}_c{chunk}",
                "vec",
                ceil(64 * 128 / vector_lanes),
                "decayed_kbeta",
                (job["kv_scale"],),
            )
            solve_cycles = sum(
                ceil((2 * 128) * row / vector_lanes)
                + (row_latency if row > 0 else 0)
                for row in range(64)
            )
            job["solve"] = add(
                f"Solve_h{head}_c{chunk}",
                "vec",
                solve_cycles,
                "solve",
                (job["t_decay"], job["decayed_kbeta"]),
            )
            job["a_decay"] = add(
                f"Adecay_h{head}_c{chunk}",
                "vec",
                ceil(64 * 64 / vector_lanes),
                "a_decay",
                (qk_ids[(key_head, chunk)],),
            )
            job["qd_kd_scale"] = add(
                f"QdKd_h{head}_c{chunk}",
                "vec",
                ceil(2 * 64 * 128 / vector_lanes),
                "qd_kd_scale",
            )
            deps_state = (prev_state,) if prev_state is not None else ()
            job["kc_state"] = add(
                f"KcS_h{head}_c{chunk}",
                "sa",
                318,
                "kc_state",
                (job["solve"],) + deps_state,
            )
            job["qd_state"] = add(
                f"QdS_h{head}_c{chunk}",
                "sa",
                318,
                "qd_state",
                (job["qd_kd_scale"],) + deps_state,
            )
            job["vnew"] = add(
                f"Vnew_h{head}_c{chunk}",
                "vec",
                ceil(64 * 128 / vector_lanes),
                "vnew",
                (job["solve"], job["kc_state"]),
            )
            job["intra"] = add(
                f"Intra_h{head}_c{chunk}",
                "sa",
                254,
                "intra",
                (job["vnew"], job["a_decay"]),
            )
            job["state_gemm"] = add(
                f"StateGemm_h{head}_c{chunk}",
                "sa",
                318,
                "state_gemm",
                (job["vnew"], job["qd_kd_scale"]) + deps_state,
            )
            job["state_epilogue"] = add(
                f"StateEpilogue_h{head}_c{chunk}",
                "vec",
                ceil(128 * 128 / vector_lanes),
                "state_epilogue",
                (job["state_gemm"],) + deps_state,
            )
            job["output_add"] = add(
                f"OutputAdd_h{head}_c{chunk}",
                "vec",
                ceil(64 * 128 / vector_lanes),
                "output_add",
                (job["qd_state"], job["intra"]),
            )
            job_ops[(head, chunk)] = job
            state_ready[head] = job["state_epilogue"]

    for op in ops:
        for dep in op["deps"]:
            ops[dep]["succs"].append(op["id"])
    return ops


def schedule(ops: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    bottom = [0] * len(ops)
    for op_id in reversed(range(len(ops))):
        op = ops[op_id]
        bottom[op_id] = op["duration"] + max(
            (bottom[succ] for succ in op["succs"]), default=0
        )

    indegree = [len(op["deps"]) for op in ops]
    queues: dict[str, list[tuple[int, int, int]]] = {"sa": [], "vec": []}
    if policy not in {"critical_path", "fifo"}:
        raise ValueError(policy)

    def push(op_id: int) -> None:
        op = ops[op_id]
        priority = -bottom[op_id] if policy == "critical_path" else 0
        heapq.heappush(queues[op["engine"]], (priority, op_id, op_id))

    for op_id, degree in enumerate(indegree):
        if degree == 0:
            push(op_id)

    done: set[int] = set()
    started: set[int] = set()
    running: dict[str, tuple[int, int]] = {}
    busy = {"sa": 0, "vec": 0}
    time = 0
    dispatches: list[dict[str, Any]] = []

    while len(done) < len(ops):
        for engine in ("sa", "vec"):
            if engine in running:
                continue
            while queues[engine] and queues[engine][0][2] in started:
                heapq.heappop(queues[engine])
            if queues[engine]:
                _, _, op_id = heapq.heappop(queues[engine])
                op = ops[op_id]
                started.add(op_id)
                end_time = time + op["duration"]
                running[engine] = (end_time, op_id)
                busy[engine] += op["duration"]
                if len(dispatches) < 80:
                    dispatches.append(
                        {
                            "start": time,
                            "end": end_time,
                            "engine": engine,
                            "kind": op["kind"],
                        }
                    )

        if not running:
            raise RuntimeError("dependency graph deadlocked")
        time = min(end for end, _ in running.values())
        completed = [
            (engine, op_id)
            for engine, (end, op_id) in running.items()
            if end == time
        ]
        for engine, op_id in completed:
            del running[engine]
            done.add(op_id)
        for _, op_id in completed:
            for succ in ops[op_id]["succs"]:
                indegree[succ] -= 1
                if indegree[succ] == 0:
                    push(succ)

    return {
        "makespan_cycles_per_gdn_layer": time,
        "sa_busy_cycles_per_gdn_layer": busy["sa"],
        "vector_busy_cycles_per_gdn_layer": busy["vec"],
        "sa_utilization": busy["sa"] / time,
        "vector_utilization": busy["vec"] / time,
        "resource_demand_bound_cycles": max(busy.values()),
        "schedule_policy": policy,
        "first_dispatches": dispatches,
        "operation_count": len(ops),
    }


def main() -> None:
    p24 = audit_prefill_gdn_chunk64_rebaseline(
        Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    )
    p24_old_recurrent_sa_cycles_per_layer = 8 * 32 * 2 * 1716
    rows = []
    for lanes in (128, 256, 512):
        for policy in ("critical_path", "fifo"):
            result = schedule(build_recurrence_graph(lanes, row_latency=2), policy)
            total_recurrent_cycles = result["makespan_cycles_per_gdn_layer"] * GDN_LAYERS
            total_partial_cycles = (
                p24["macro_cycles"]["total"]
                - p24_old_recurrent_sa_cycles_per_layer * GDN_LAYERS
                + total_recurrent_cycles
            )
            rows.append(
                {
                    "fp32_vector_lanes_per_cycle": lanes,
                    **result,
                    "recurrent_subgraph_cycles_per_full_prefill": total_recurrent_cycles,
                    "p24_replaced_partial_path_cycles": total_partial_cycles,
                    "p24_replaced_partial_path_time_s": total_partial_cycles / 500_000_000,
                }
            )

    result = {
        "schema": "tvsim.qwen35_gdn_recurrence_event_schedule.v1",
        "scope": {
            "one_p_core": True,
            "one_gdn_layer_16_chunks_32_value_heads": True,
            "one_sa_one_fp32_vector_resource": True,
            "qk_shared_per_key_head_chunk": True,
            "p24_partial_baseline_s": p24["ttft_macro_s"],
            "included": [
                "SA wavefront GEMMs: shared QK, T, KcS, QdS, intra output, state update",
                "FP32 vector: Kbeta/Vbeta scale, T and A decay multiply, decayed Kbeta, Qd/Kd scale, paired RHS triangular solve, Vnew, state epilogue, output add",
                "per-head sequential recurrent state dependency across 16 chunks",
            ],
            "excluded": [
                "QKV and beta/decay projection latency; all chunk inputs are assumed ready at t=0",
                "pairwise-decay/cumulative-decay exponent SFU service and other GDN SFU/vector ops",
                "SRAM ports, finite buffers, bank conflicts, DRAM/NoC service and backpressure",
                "normalization, Z gate, output projection, FFN and inter-layer scheduling are retained as the P24 serialized background",
                "FP32 SA implementation or numerical validation of mixed precision",
            ],
        },
        "scheduler": {
            "critical_path": "work-conserving list scheduling; ready operation with longest remaining DAG path first on each resource",
            "fifo": "work-conserving list scheduling; oldest ready operation first on each resource",
            "vector_lane_cases": [128, 256, 512],
            "row_dependency_latency_cycles": 2,
        },
        "results": rows,
        "limitations": [
            "This is a recurrence-subgraph event schedule with unlimited queues, not a full-layer or full-model event simulator",
            "The SA wavefront proxy still assumes the selected GDN matrix precision can execute at the modeled schedule",
            "The P24 partial path serializes the replaced GDN recurrence against its surrounding projections/FFN; opportunities to overlap across those boundaries are not credited",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(
            f"FP32 lanes={row['fp32_vector_lanes_per_cycle']:3d} "
            f"policy={row['schedule_policy']:12s} "
            f"layer={row['makespan_cycles_per_gdn_layer']:9d} cycles "
            f"partial={row['p24_replaced_partial_path_time_s']:.6f} s"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
