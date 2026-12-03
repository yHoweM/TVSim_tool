"""Replay GDN recurrence and projections with finite SRAM/external resources.

The P31 lifetime policies remain available for regression tests. P32 models
shared QK/state banks, P33 adds job-private addresses and ports, and P34 adds
Yg/weight/X/Out-staging traffic. P35-compatible operation metadata adds DMA
operations and conservative DRAM/NoC/DMA streams to the same event timeline.
Legacy graphs without that metadata retain their historical behavior.
"""
from __future__ import annotations

import heapq
import json
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from tvsim_core.targets.qwen35 import (
    GDN_LAYERS,
    Qwen35PrefillConfig,
    audit_prefill_gdn_chunk64_rebaseline,
)
from model_validation.runners.tvsim2_qwen35.gdn_job_bank import (
    GDNJobBankAllocator,
    JobPlan,
)
from model_validation.runners.tvsim2_qwen35.gdn_output_path import (
    OUT_TILE_KIB,
    WEIGHT_READ_KIB_PER_OUT_TILE,
    YG_CHUNK_KIB,
    YG_READ_KIB_PER_OUT_TILE,
    out_staging_address,
    qk_bank,
    x_output_address,
    yg_address,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule import (
    build_recurrence_graph,
)

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_intermediate_backpressure/"
    "qwen35_gdn_intermediate_backpressure_v4.json"
)
QK_TILE_KIB = 16
BANK_KIB = 64
BANK_BYTES_PER_CYCLE = 128  # 1024-bit port at one transfer per cycle
JOB_NAME = re.compile(r"_h(?P<head>\d+)_c(?P<chunk>\d+)$")
JOB_RESIDENT_KIB = 97  # Q/K/V FP32 copies (96) + beta/decay vectors (1)
PAIRWISE_DECAY_KIB = 16
SOLVER_STAGING_KIB = 32
JOB_SCRATCH_CANDIDATES = {
    ("resident", False): 417,
    ("resident", True): 385,
    ("last_use", False): 321,
    ("last_use", True): 289,
}
JOB_OUTPUT_KIB = {
    "kv_scale": 64,
    "t_gemm": 16,
    "t_decay": 16,
    "decayed_kbeta": 32,
    "solve": 64,
    "a_decay": 16,
    "qd_kd_scale": 64,
    "kc_state": 32,
    "qd_state": 32,
    "vnew": 32,
    "intra": 32,
    "state_gemm": 64,
}


def _job_key(op: dict[str, Any]) -> tuple[int, int]:
    match = JOB_NAME.search(op["name"])
    if match is None:
        raise ValueError(f"operation has no head/chunk suffix: {op['name']}")
    return int(match.group("head")), int(match.group("chunk"))


def gate_qd_state_until_solve(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add a QdS <- solve dependency to prevent early QdS output overlap."""
    gated = deepcopy(ops)
    solve_by_job = {
        _job_key(op): op["id"] for op in gated if op["kind"] == "solve"
    }
    for op in gated:
        if op["kind"] != "qd_state":
            continue
        solve = solve_by_job[_job_key(op)]
        if solve not in op["deps"]:
            op["deps"].add(solve)
            gated[solve]["succs"].append(op["id"])
    return gated


def schedule_bounded_intermediates(
    ops: list[dict[str, Any]],
    job_capacity: int | None,
    qk_capacity_tiles: int | None,
    *,
    input_policy: str = "resident",
    job_scratch_kib: int = 417,
    port_model: str = "off",
    job_port_model: str = "off",
    job_bank_count: int = 6,
    external_bytes_per_cycle: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Oldest-ready FIFO among operations with storage and bank-port credits.

    A job slot is acquired by its first non-QK operation and released after both
    state_epilogue and output_add complete.  A QK tile is reserved at SA issue
    and released after both paired A-decay consumers complete.  The last_use
    input policy releases V after KV scale, Q/K after Qd/Kd scale, and control
    vectors after both solve and Qd/Kd scale; resident keeps all 97 KiB for the
    whole job. P32's shared-bank behavior is unchanged when job_port_model is
    off. P33 adds private banks and traffic. External P34 Out operations bypass
    job admission and use the same fixed-bank busy timeline; QK and Out staging
    share one physical bank selected by job_bank_count.
    """
    if job_capacity is not None and job_capacity < 1:
        raise ValueError("job capacity must be positive or None")
    if qk_capacity_tiles is not None and qk_capacity_tiles < 1:
        raise ValueError("QK capacity must be positive or None")
    if input_policy not in {"resident", "last_use"}:
        raise ValueError("input policy must be resident or last_use")
    if job_scratch_kib < 1:
        raise ValueError("job scratch must be positive")
    if port_model not in {"off", "1rw", "1r1w"}:
        raise ValueError("port model must be off, 1rw, or 1r1w")
    if job_port_model not in {"off", "audit", "1rw", "1r1w"}:
        raise ValueError("job port model must be off, audit, 1rw, or 1r1w")
    external_bytes_per_cycle = external_bytes_per_cycle or {}
    if any(value <= 0 for value in external_bytes_per_cycle.values()):
        raise ValueError("external bandwidth must be positive")
    job_banks = (
        None
        if job_port_model == "off"
        else GDNJobBankAllocator(ops, JOB_OUTPUT_KIB, bank_count=job_bank_count)
    )

    qk_consumers: dict[int, int] = {}
    for op in ops:
        if op["kind"] == "a_decay":
            qk_deps = [dep for dep in op["deps"] if ops[dep]["kind"] == "qk"]
            if len(qk_deps) != 1:
                raise RuntimeError(f"expected one QK dependency for {op['name']}")
            qk_consumers[qk_deps[0]] = qk_consumers.get(qk_deps[0], 0) + 1
    remaining_qk_consumers = dict(qk_consumers)

    solve_by_job = {
        _job_key(op): op["id"] for op in ops if op["kind"] == "solve"
    }
    job_consumers: dict[int, list[int]] = {}
    for op in ops:
        if op["kind"] not in JOB_OUTPUT_KIB:
            continue
        if op["kind"] == "kv_scale":
            # Vbeta is a solve RHS; retain Kbeta/Vbeta until solve completion.
            job_consumers[op["id"]] = [solve_by_job[_job_key(op)]]
        else:
            job_consumers[op["id"]] = list(op["succs"])
    remaining_job_consumers = {
        producer: len(consumers) for producer, consumers in job_consumers.items()
    }
    consumer_to_job_producers: dict[int, list[int]] = defaultdict(list)
    for producer, consumers in job_consumers.items():
        for consumer in consumers:
            consumer_to_job_producers[consumer].append(producer)

    indegree = [len(op["deps"]) for op in ops]
    engines = tuple(engine for engine in ("sa", "vec", "dma") if any(op["engine"] == engine for op in ops))
    ready: dict[str, list[tuple[int, int]]] = {engine: [] for engine in engines}
    for op_id, degree in enumerate(indegree):
        if degree == 0:
            heapq.heappush(ready[ops[op_id]["engine"]], (op_id, op_id))

    started: set[int] = set()
    done: set[int] = set()
    running: dict[str, tuple[int, int]] = {}
    active_jobs: dict[tuple[int, int], int] = {}
    job_input_kib: dict[tuple[int, int], int] = defaultdict(int)
    job_decay_kib: dict[tuple[int, int], int] = defaultdict(int)
    job_decay_remaining: dict[tuple[int, int], int] = defaultdict(int)
    job_control_remaining: dict[tuple[int, int], int] = defaultdict(int)
    job_k_remaining: dict[tuple[int, int], int] = defaultdict(int)
    job_transient_kib: dict[tuple[int, int], int] = defaultdict(int)
    job_staging_kib: dict[tuple[int, int], int] = defaultdict(int)
    qk_used = 0
    peak_jobs = 0
    peak_qk = 0
    peak_scratch_kib = 0
    peak_job_live_kib = 0
    peak_job_transient_kib = 0
    peak_job_live_operation = ""
    busy = {engine: 0 for engine in engines}
    external_busy: dict[str, int] = defaultdict(int)
    stall = defaultdict(int, {
        "sa_qk_credit": 0,
        "sa_job_credit": 0,
        "vec_job_credit": 0,
        "sa_qk_port": 0,
        "vec_qk_port": 0,
        "sa_state_port": 0,
        "vec_state_port": 0,
        "sa_job_port": 0,
        "vec_job_port": 0,
        "sa_job_bank_capacity": 0,
        "vec_job_bank_capacity": 0,
        "sa_yg_port": 0,
        "vec_yg_port": 0,
        "sa_weight_port": 0,
        "sa_x_port": 0,
        "vec_x_port": 0,
        "sa_out_staging_port": 0,
        "vec_out_staging_port": 0,
    })
    bank_busy_until: dict[tuple[Any, ...], int] = defaultdict(int)
    time = 0

    def scratch_kib() -> int:
        return len(active_jobs) * job_scratch_kib + qk_used * QK_TILE_KIB

    def port_requirements(
        op: dict[str, Any],
        job_plan: JobPlan | None,
    ) -> list[tuple[tuple[Any, ...], int, int, str, str]]:
        requirements: list[tuple[tuple[Any, ...], int, int, str, str]] = []
        kind = op["kind"]
        if port_model != "off":
            if kind in {"qk", "a_decay"}:
                read = 0 if kind == "qk" else QK_TILE_KIB
                write = QK_TILE_KIB if kind == "qk" else 0
                requirements.append((("fixed", qk_bank(job_bank_count)), read, write, "qk_port", port_model))
            if kind in {"kc_state", "qd_state"}:
                head = _job_key(op)[0]
                requirements.append((("state", head), 64, 0, "state_port", port_model))
            if kind == "state_epilogue":
                head = _job_key(op)[0]
                requirements.append((("state", head), 64, 64, "state_port", port_model))
            if kind == "output_add" and op.get("fused_yg_gate", False):
                head, chunk = _job_key(op)
                address = yg_address(head, chunk)
                requirements.append(
                    (("fixed", address["bank"]), 0, YG_CHUNK_KIB, "yg_port", port_model)
                )
            if kind == "out_projection":
                output_tile = op["output_tile"]
                staging = out_staging_address(output_tile, job_bank_count)
                for bank in range(40, 48):
                    requirements.append(
                        (("fixed", bank), YG_READ_KIB_PER_OUT_TILE // 8, 0, "yg_port", port_model)
                    )
                cache_banks = op.get("weight_cache_banks")
                if cache_banks is not None:
                    refill = 64 if op.get("weight_refill", False) else 0
                    for bank in cache_banks:
                        requirements.append(
                            (("fixed", bank), 64, refill, "weight_cache_port", port_model)
                        )
                else:
                    refill = WEIGHT_READ_KIB_PER_OUT_TILE if op.get("weight_refill", False) else 0
                    requirements.append(
                        (("fixed", 48), WEIGHT_READ_KIB_PER_OUT_TILE, refill, "weight_port", port_model)
                    )
                requirements.append(
                    (("fixed", staging["bank"]), 0, OUT_TILE_KIB, "out_staging_port", port_model)
                )
            if kind == "out_residual":
                output_tile = op["output_tile"]
                x_address = x_output_address(output_tile)
                staging = out_staging_address(output_tile, job_bank_count)
                requirements.extend(
                    [
                        (("fixed", x_address["bank"]), OUT_TILE_KIB, OUT_TILE_KIB, "x_port", port_model),
                        (("fixed", staging["bank"]), OUT_TILE_KIB, 0, "out_staging_port", port_model),
                    ]
                )
            for traffic in op.get("extra_port_traffic", []):
                requirements.append(
                    (
                        ("fixed", traffic["bank"]),
                        traffic["read_kib"],
                        traffic["write_kib"],
                        traffic["reason"],
                        port_model,
                    )
                )
        if (
            job_plan is not None
            and job_banks is not None
            and job_port_model != "audit"
        ):
            requirements.extend(
                (bank, read, write, reason, job_port_model)
                for bank, read, write, reason in job_plan.ports
            )
        combined: dict[tuple[tuple[Any, ...], str, str], list[int]] = {}
        for bank, read, write, reason, model in requirements:
            key = (bank, reason, model)
            totals = combined.setdefault(key, [0, 0])
            totals[0] += read
            totals[1] += write
        return [
            (bank, read, write, reason, model)
            for (bank, reason, model), (read, write) in combined.items()
        ]

    def bandwidth_requirements(op: dict[str, Any]) -> list[tuple[tuple[Any, ...], int, str]]:
        transfer_kib = op.get("external_transfer_kib", 0)
        if not transfer_kib:
            return []
        missing = {"dram", "noc", "dma"} - set(external_bytes_per_cycle)
        if missing:
            raise ValueError(f"missing external bandwidth for {sorted(missing)}")
        return [
            (
                ("bandwidth", name),
                (transfer_kib * 1024 + external_bytes_per_cycle[name] - 1)
                // external_bytes_per_cycle[name],
                name,
            )
            for name in ("dram", "noc", "dma")
        ]

    @staticmethod
    def port_cycles(read_kib: int, write_kib: int, model: str) -> int:
        transactions = read_kib + write_kib if model == "1rw" else max(read_kib, write_kib)
        return transactions * 1024 // BANK_BYTES_PER_CYCLE

    def dispatch(engine: str) -> tuple[bool, str | None]:
        nonlocal qk_used, peak_jobs, peak_qk, peak_scratch_kib
        nonlocal peak_job_live_kib, peak_job_transient_kib, peak_job_live_operation
        heap = ready[engine]
        skipped: list[tuple[int, int]] = []
        selected: int | None = None
        selected_plan: JobPlan | None = None
        selected_requirements: list[tuple[tuple[Any, ...], int, int, str, str]] = []
        selected_bandwidth: list[tuple[tuple[Any, ...], int, str]] = []
        block_reason: str | None = None
        while heap:
            item = heapq.heappop(heap)
            op_id = item[1]
            if op_id in started:
                continue
            op = ops[op_id]
            job_plan: JobPlan | None = None
            if op["kind"] == "qk":
                if qk_capacity_tiles is not None and qk_used >= qk_capacity_tiles:
                    skipped.append(item)
                    block_reason = "qk_credit"
                    continue
            elif not op.get("external", False):
                job = _job_key(op)
                new_job = job not in active_jobs
                if (
                    new_job
                    and job_capacity is not None
                    and len(active_jobs) >= job_capacity
                ):
                    skipped.append(item)
                    block_reason = "job_credit"
                    continue
                if job_banks is not None:
                    job_plan = job_banks.plan(job, op, new_job)
                    if job_plan is None:
                        skipped.append(item)
                        block_reason = "job_bank_capacity"
                        continue
            requirements = port_requirements(op, job_plan)
            bandwidth = bandwidth_requirements(op)
            busy_port = next(
                (
                    (bank, reason)
                    for bank, _, _, reason, _ in requirements
                    if bank_busy_until[bank] > time
                ),
                None,
            )
            if busy_port is None:
                busy_port = next(
                    (
                        (resource, reason)
                        for resource, _, reason in bandwidth
                        if bank_busy_until[resource] > time
                    ),
                    None,
                )
            if busy_port is not None:
                skipped.append(item)
                block_reason = busy_port[1]
                continue
            selected = op_id
            selected_plan = job_plan
            selected_requirements = requirements
            selected_bandwidth = bandwidth
            break
        for item in skipped:
            heapq.heappush(heap, item)
        if selected is None:
            return False, block_reason

        started.add(selected)
        op = ops[selected]
        if op["kind"] == "qk":
            qk_used += 1
            peak_qk = max(peak_qk, qk_used)
        elif not op.get("external", False):
            job = _job_key(op)
            if job not in active_jobs:
                active_jobs[job] = 0
                job_input_kib[job] = JOB_RESIDENT_KIB
                job_decay_kib[job] = PAIRWISE_DECAY_KIB
                job_decay_remaining[job] = 2  # T-decay and A-decay consumers
                job_control_remaining[job] = 2  # solve and Qd/Kd scale consumers
                job_k_remaining[job] = 2  # KV scale and Qd/Kd scale both read K
                peak_jobs = max(peak_jobs, len(active_jobs))
            kind = op["kind"]
            if kind in JOB_OUTPUT_KIB:
                job_transient_kib[job] += JOB_OUTPUT_KIB[kind]
            if kind == "solve":
                job_staging_kib[job] += SOLVER_STAGING_KIB
            if job_banks is not None and selected_plan is not None:
                job_banks.commit(job, selected_plan, op["name"])
            peak_job_transient_kib = max(
                peak_job_transient_kib, job_transient_kib[job]
            )
            live = (
                job_input_kib[job]
                + job_decay_kib[job]
                + job_transient_kib[job]
                + job_staging_kib[job]
            )
            if live > peak_job_live_kib:
                peak_job_live_kib = live
                peak_job_live_operation = op["name"]
        peak_scratch_kib = max(peak_scratch_kib, scratch_kib())
        service = op["duration"]
        for bank, read, write, _, model in selected_requirements:
            service = max(service, port_cycles(read, write, model))
        for _, transfer_cycles, _ in selected_bandwidth:
            service = max(service, transfer_cycles)
        for bank, *_ in selected_requirements:
            # Conservative macro-port model: the selected operation owns every
            # touched bank for its complete service interval.
            bank_busy_until[bank] = time + service
        for resource, _, name in selected_bandwidth:
            # External streams use the same conservative full-operation hold.
            bank_busy_until[resource] = time + service
            external_busy[name] += service
        running[engine] = (time + service, selected)
        busy[engine] += service
        return True, None

    while len(done) < len(ops):
        blocked_now: dict[str, str | None] = {engine: None for engine in engines}
        for engine in engines:
            if engine in running:
                continue
            issued, reason = dispatch(engine)
            blocked_now[engine] = None if issued else reason

        if not running:
            raise RuntimeError(
                f"deadlock at cycle {time}; jobs={list(active_jobs)}, QK={qk_used}; "
                f"blocked={blocked_now}"
            )
        next_time = min(end for end, _ in running.values())
        delta = next_time - time
        for engine in engines:
            reason = blocked_now[engine]
            if engine not in running and reason is not None:
                stall[f"{engine}_{reason}"] += delta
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
            if op["kind"] in {"t_decay", "a_decay"}:
                job = _job_key(op)
                job_decay_remaining[job] -= 1
                if job_decay_remaining[job] == 0:
                    job_decay_kib[job] -= PAIRWISE_DECAY_KIB
                    if job_banks is not None:
                        job_banks.release(job, "pairwise_decay")
            for producer in consumer_to_job_producers.get(op_id, []):
                remaining_job_consumers[producer] -= 1
                if remaining_job_consumers[producer] == 0:
                    producer_op = ops[producer]
                    producer_job = _job_key(producer_op)
                    job_transient_kib[producer_job] -= JOB_OUTPUT_KIB[
                        producer_op["kind"]
                    ]
                    if job_banks is not None:
                        job_banks.release_output(producer_job, producer_op["kind"])
            if input_policy == "last_use" and op["kind"] in {
                "kv_scale", "qd_kd_scale", "solve"
            }:
                job = _job_key(op)
                if op["kind"] == "kv_scale":
                    job_input_kib[job] -= 32  # V last used by Kbeta/Vbeta scale
                    if job_banks is not None:
                        job_banks.release_input(job, "V")
                if op["kind"] == "qd_kd_scale":
                    job_input_kib[job] -= 32  # Q last used by Qd/Kd scale
                    if job_banks is not None:
                        job_banks.release_input(job, "Q")
                if op["kind"] in {"kv_scale", "qd_kd_scale"}:
                    job_k_remaining[job] -= 1
                    if job_k_remaining[job] == 0:
                        job_input_kib[job] -= 32
                        if job_banks is not None:
                            job_banks.release_input(job, "K")
                if op["kind"] in {"solve", "qd_kd_scale"}:
                    job_control_remaining[job] -= 1
                    if job_control_remaining[job] == 0:
                        job_input_kib[job] -= 1
                        if job_banks is not None:
                            job_banks.release_input(job, "control")
            if op["kind"] == "solve":
                job = _job_key(op)
                job_staging_kib[job] -= SOLVER_STAGING_KIB
                if job_banks is not None:
                    job_banks.release(job, "solve_staging")
            if op["kind"] in {"state_epilogue", "output_add"}:
                job = _job_key(op)
                active_jobs[job] += 1
                if active_jobs[job] == 2:
                    del active_jobs[job]
                    if job_banks is not None:
                        job_banks.release_job(job)
        for _, op_id in completed:
            for succ in ops[op_id]["succs"]:
                indegree[succ] -= 1
                if indegree[succ] == 0:
                    heapq.heappush(ready[ops[succ]["engine"]], (succ, succ))

    assert not active_jobs
    assert qk_used == 0
    assert all(
        value == (JOB_RESIDENT_KIB if input_policy == "resident" else 0)
        for value in job_input_kib.values()
    )
    assert all(value == 0 for value in job_decay_kib.values())
    assert all(
        value == (2 if input_policy == "resident" else 0)
        for value in job_k_remaining.values()
    )
    assert all(value == 0 for value in job_transient_kib.values())
    assert all(value == 0 for value in job_staging_kib.values())
    assert job_banks is None or not job_banks.active
    dedicated_bank_kib = (
        peak_jobs * ((job_scratch_kib + BANK_KIB - 1) // BANK_KIB) * BANK_KIB
        + ((peak_qk * QK_TILE_KIB + BANK_KIB - 1) // BANK_KIB) * BANK_KIB
    )
    return {
        "makespan_cycles_per_gdn_layer": time,
        "sa_busy_cycles_per_gdn_layer": busy["sa"],
        "vector_busy_cycles_per_gdn_layer": busy["vec"],
        "sa_qk_credit_backpressure_cycles": stall["sa_qk_credit"],
        "sa_job_credit_backpressure_cycles": stall["sa_job_credit"],
        "vec_job_credit_backpressure_cycles": stall["vec_job_credit"],
        "sa_qk_port_backpressure_cycles": stall["sa_qk_port"],
        "vec_qk_port_backpressure_cycles": stall["vec_qk_port"],
        "sa_state_port_backpressure_cycles": stall["sa_state_port"],
        "vec_state_port_backpressure_cycles": stall["vec_state_port"],
        "sa_job_port_backpressure_cycles": stall["sa_job_port"],
        "vec_job_port_backpressure_cycles": stall["vec_job_port"],
        "sa_job_bank_capacity_backpressure_cycles": stall["sa_job_bank_capacity"],
        "vec_job_bank_capacity_backpressure_cycles": stall["vec_job_bank_capacity"],
        "sa_yg_port_backpressure_cycles": stall["sa_yg_port"],
        "vec_yg_port_backpressure_cycles": stall["vec_yg_port"],
        "sa_weight_port_backpressure_cycles": stall["sa_weight_port"],
        "sa_x_port_backpressure_cycles": stall["sa_x_port"],
        "vec_x_port_backpressure_cycles": stall["vec_x_port"],
        "sa_out_staging_port_backpressure_cycles": stall["sa_out_staging_port"],
        "vec_out_staging_port_backpressure_cycles": stall["vec_out_staging_port"],
        "port_model": port_model,
        "job_port_model": job_port_model,
        "job_address": None if job_banks is None else job_banks.summary(),
        "bank_bytes_per_cycle": BANK_BYTES_PER_CYCLE,
        "sa_utilization": busy["sa"] / time,
        "vector_utilization": busy["vec"] / time,
        "job_capacity": job_capacity,
        "qk_capacity_tiles": qk_capacity_tiles,
        "nominal_capacity_kib": (
            None if job_capacity is None or qk_capacity_tiles is None
            else job_capacity * job_scratch_kib + qk_capacity_tiles * QK_TILE_KIB
        ),
        "peak_jobs": peak_jobs,
        "qk_buffer_peak_tiles": peak_qk,
        "scratch_peak_kib": peak_scratch_kib,
        "scratch_peak_copack_bank_kib": (
            (peak_scratch_kib + BANK_KIB - 1) // BANK_KIB
        ) * BANK_KIB,
        "scratch_peak_dedicated_bank_kib": dedicated_bank_kib,
        "input_policy": input_policy,
        "job_scratch_kib": job_scratch_kib,
        "job_initial_input_kib": JOB_RESIDENT_KIB,
        "job_transient_peak_kib": peak_job_transient_kib,
        "job_live_peak_kib_including_staging": peak_job_live_kib,
        "job_live_peak_operation": peak_job_live_operation,
        "job_live_exceeds_417kib": peak_job_live_kib > job_scratch_kib,
        "job_live_exceeds_static_candidate": peak_job_live_kib > job_scratch_kib,
        "operation_count": len(ops),
        "dma_busy_cycles_per_gdn_layer": busy.get("dma", 0),
        "external_bytes_per_cycle": dict(external_bytes_per_cycle),
        "external_resource_busy_cycles": dict(external_busy),
        "external_resource_utilization": {
            name: cycles / time for name, cycles in external_busy.items()
        },
        "external_resource_stall_cycles": {
            name: sum(stall[f"{engine}_{name}"] for engine in engines)
            for name in external_bytes_per_cycle
        },
        "backpressure_cycles_by_engine_reason": dict(stall),
    }


def main() -> None:
    p24 = audit_prefill_gdn_chunk64_rebaseline(
        Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    )
    old_recurrent_sa_cycles_per_layer = 8 * 32 * 2 * 1716
    rows: list[dict[str, Any]] = []
    for port_model in ("off", "1rw", "1r1w"):
        for lanes in (128, 256, 512):
            graph = build_recurrence_graph(lanes, row_latency=2)
            for jobs, qk_tiles in ((1, 1), (2, 2), (None, None)):
                row = schedule_bounded_intermediates(
                    graph,
                    jobs,
                    qk_tiles,
                    input_policy="last_use",
                    job_scratch_kib=321,
                    port_model=port_model,
                )
                recurrent_cycles = row["makespan_cycles_per_gdn_layer"] * GDN_LAYERS
                partial_cycles = (
                    p24["macro_cycles"]["total"]
                    - old_recurrent_sa_cycles_per_layer * GDN_LAYERS
                    + recurrent_cycles
                )
                rows.append(
                    {
                        "fp32_vector_lanes_per_cycle": lanes,
                        "qd_state_gated_until_solve": False,
                        **row,
                        "p24_replaced_partial_path_cycles": partial_cycles,
                    }
                )

    result = {
        "schema": "tvsim.qwen35_gdn_intermediate_backpressure.v4",
        "scope": {
            "one_p_core_one_gdn_layer": True,
            "scheduler": "oldest-ready FIFO among operations with an admitted job slot, QK credit and free modeled bank port",
            "input_policy": "last_use",
            "job_scratch_kib": 321,
            "qd_state_gated_until_solve": False,
            "job_lifetime": "first non-QK operation issue until state_epilogue and output_add both complete",
            "qk_tile_kib": QK_TILE_KIB,
            "qk_lifetime": "QK SA issue until both paired A-decay operations complete",
            "bank_kib": BANK_KIB,
            "bank_bytes_per_cycle": BANK_BYTES_PER_CYCLE,
            "bank_bits_per_cycle": BANK_BYTES_PER_CYCLE * 8,
            "capacity_bank_mapping": "each job scratch rounded independently; two QK tiles co-pack into one 64-KiB bank",
            "port_bank_mapping": "one shared QK bank and one independent 64-KiB state bank per value head",
            "port_models": {
                "off": "P31 capacity-only baseline; no bank-port serialization",
                "1rw": "one read or write transfer per cycle; state epilogue reads and writes 128 KiB in total",
                "1r1w": "one read and one write per cycle; state epilogue max(64-KiB read, 64-KiB write)",
            },
            "port_service": "QK/A-decay=16 KiB; KcS/QdS=64-KiB state read; operation service=max(compute cycles, bank-service cycles)",
            "port_occupancy": "conservative macro model: an issued operation owns its modeled bank for the complete service interval",
            "sp4_remaining_scratch_budget_kib": 4096 - 3264,
            "fixed_non_scratch_pools_kib": 3264,
            "p24_partial_baseline_cycles": p24["macro_cycles"]["total"],
        },
        "results": rows,
        "limitations": [
            "Static job slots follow the measured event live peak but do not prove a physical address map",
            "Only the shared QK bank and per-head state banks have port service; job-local scratch and all other SRAM pools remain unmodeled",
            "Port service is a conservative operation-level occupancy model, not beat-level SRAM timing",
            "Projection, SFU, DRAM/NoC, normalization, output projection, FFN and thermal timing remain outside the recurrence graph",
            "FP32 SA implementation and mixed-precision numerical correctness remain unvalidated",
            "P24 replacement remains a partial path, not final TTFT",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        jobs = "inf" if row["job_capacity"] is None else row["job_capacity"]
        qk = "inf" if row["qk_capacity_tiles"] is None else row["qk_capacity_tiles"]
        print(
            f"port={row['port_model']:4s} lanes={row['fp32_vector_lanes_per_cycle']:3d} "
            f"jobs={jobs!s:>3} QK={qk!s:>3} "
            f"layer={row['makespan_cycles_per_gdn_layer']:9d} cycles "
            f"QKstall={row['sa_qk_port_backpressure_cycles'] + row['vec_qk_port_backpressure_cycles']:9d} "
            f"StateStall={row['sa_state_port_backpressure_cycles'] + row['vec_state_port_backpressure_cycles']:9d} "
            f"bank={row['scratch_peak_dedicated_bank_kib']:5d} KiB"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
