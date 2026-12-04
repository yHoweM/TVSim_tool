"""Global multi-core Qwen3.5 weight unicast/broadcast event replay.

All cores share one DRAM weight/activation resource and one global timeline.
Each core retains one or two SA slots (P63), one vector/DMA engine, SRAM banks,
NoC leaf and job/QK storage.  Broadcast weight operations issue only when the
same oldest ready SA operation is available on every core and each core has a
free SA slot; collective barriers require all SA slots to be idle.  X,
checkpoints, KV and GDN state transfers remain private; P38 also supports a
collective LM-Head barrier.

Weight transfers are operation-level streams.  A 16-KiB one-slot leaf FIFO
alternates production/consumption; two or more slots allow overlap.  Producer
and consumer backpressure throttle the stream rather than assuming a 512-KiB
FIFO.  This is not beat-level NoC or command-level DRAM timing.
"""
from __future__ import annotations

import heapq
import re
from collections import defaultdict
from math import ceil
from typing import Any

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
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    BANK_BYTES_PER_CYCLE,
    JOB_OUTPUT_KIB,
    JOB_RESIDENT_KIB,
    PAIRWISE_DECAY_KIB,
    QK_TILE_KIB,
    SOLVER_STAGING_KIB,
)

JOB_NAME = re.compile(r"_h(?P<head>\d+)_c(?P<chunk>\d+)$")
LAYER_NAME = re.compile(r"^L(?P<layer>\d+)_")
WEIGHT_KINDS = {
    "input_projection",
    "ba_projection",
    "out_projection",
    "gqa_projection",
    "ffn_gate_up",
    "ffn_down",
    "decode_linear",
}
BARRIER_KINDS = {"prefill_lm_barrier", "decode_lm_barrier"}


def _job_key(op: dict[str, Any]) -> tuple[int, int]:
    match = JOB_NAME.search(op["name"])
    if match is None:
        raise ValueError(f"operation has no head/chunk suffix: {op['name']}")
    return int(match.group("head")), int(match.group("chunk"))


def _layer_key(op: dict[str, Any]) -> int:
    match = LAYER_NAME.match(op["name"])
    return int(match.group("layer")) if match is not None else 0


class CoreState:
    def __init__(self, core: int, ops: list[dict[str, Any]], qk_consumers: dict[int, int], job_consumers: dict[int, list[int]]) -> None:
        self.core = core
        self.indegree = [len(op["deps"]) for op in ops]
        self.ready: dict[str, list[int]] = {"sa": [], "vec": [], "dma": []}
        self.ready_ids: set[int] = set()
        self.broadcast_ready: set[int] = set()
        self.started: set[int] = set()
        self.done: set[int] = set()
        self.running: dict[tuple[str, int], tuple[int, int]] = {}
        self.busy = {"sa": 0, "vec": 0, "dma": 0}
        self.stall: dict[str, int] = defaultdict(int)
        self.bank_busy: dict[tuple[Any, ...], int] = defaultdict(int)
        self.noc_busy_until = 0
        self.dma_stream_busy_until = 0
        self.noc_busy_cycles = 0
        self.dma_stream_busy_cycles = 0
        self.broadcast_block_reason: str | None = None
        self.allocator = GDNJobBankAllocator(ops, JOB_OUTPUT_KIB, bank_count=6)
        self.active_jobs: dict[tuple[int, int], int] = {}
        self.job_input_kib: dict[tuple[int, int], int] = defaultdict(int)
        self.job_decay_kib: dict[tuple[int, int], int] = defaultdict(int)
        self.job_decay_remaining: dict[tuple[int, int], int] = defaultdict(int)
        self.job_control_remaining: dict[tuple[int, int], int] = defaultdict(int)
        self.job_k_remaining: dict[tuple[int, int], int] = defaultdict(int)
        self.job_transient_kib: dict[tuple[int, int], int] = defaultdict(int)
        self.job_staging_kib: dict[tuple[int, int], int] = defaultdict(int)
        self.remaining_qk_consumers = dict(qk_consumers)
        self.remaining_job_consumers = {
            producer: len(consumers) for producer, consumers in job_consumers.items()
        }
        self.qk_used = 0
        self.peak_jobs = 0
        self.peak_qk = 0
        self.peak_scratch_kib = 0
        self.end_time = 0


class GlobalGDNScheduler:
    """P35-compatible local contracts with global unicast or broadcast."""

    def __init__(
        self,
        ops: list[dict[str, Any]],
        core_count: int = 8,
        delivery: str = "broadcast",
        dram_bytes_per_cycle: int = 128,
        noc_bytes_per_cycle: int = 256,
        dma_bytes_per_cycle: int = 256,
        leaf_fifo_kib: int = 32,
        port_model: str = "1r1w",
        dram_arbitration: str = "round_robin",
        sa_count: int = 1,
        weight_bank_base: int = -1,
        weight_banks: tuple[int, ...] = (),
        noc_completion_latency_by_core_op: dict[tuple[int, int], int] | None = None,
        external_completion_latency_by_op: dict[int, int] | None = None,
        external_completion_latency_by_core_op: dict[tuple[int, int], int] | None = None,
        joint_completion_latency_by_core_op: dict[tuple[int, int], int] | None = None,
        collect_trace: bool = False,
    ) -> None:
        if core_count < 1:
            raise ValueError("core count must be positive")
        if sa_count not in {1, 2}:
            raise ValueError("SA count must be one or two in the current audited contract")
        if (weight_bank_base >= 0) != bool(weight_banks):
            raise ValueError("weight bank remapping requires both a base and a bank tuple")
        if len(set(weight_banks)) != len(weight_banks):
            raise ValueError("weight banks must be distinct")
        if delivery not in {"unicast", "broadcast"}:
            raise ValueError("delivery must be unicast or broadcast")
        if dram_arbitration not in {"round_robin", "fixed_priority"}:
            raise ValueError("DRAM arbitration must be round_robin or fixed_priority")
        if min(dram_bytes_per_cycle, noc_bytes_per_cycle, dma_bytes_per_cycle) < 1:
            raise ValueError("external bandwidth must be positive")
        if leaf_fifo_kib not in {16, 32, 48, 64}:
            raise ValueError("leaf FIFO must contain one to four 16-KiB slots")
        if port_model not in {"1rw", "1r1w"}:
            raise ValueError("port model must be 1rw or 1r1w")
        if any(
            op["kind"] in WEIGHT_KINDS and not op.get("external_transfer_kib", 0)
            for op in ops
        ):
            raise ValueError("P37 requires a non-resident P35 weight-stream graph")
        noc_delays = dict(noc_completion_latency_by_core_op or {})
        if any(
            core < 0 or core >= core_count or op_id < 0 or op_id >= len(ops) or delay < 0
            for (core, op_id), delay in noc_delays.items()
        ):
            raise ValueError("per-core operation NoC delays must be non-negative and refer to valid endpoints")
        external_delays = dict(external_completion_latency_by_op or {})
        if any(
            op_id < 0 or op_id >= len(ops) or delay < 0
            for op_id, delay in external_delays.items()
        ):
            raise ValueError("per-operation external delays must be non-negative and refer to valid ops")
        external_core_delays = dict(external_completion_latency_by_core_op or {})
        if any(
            core < 0 or core >= core_count or op_id < 0 or op_id >= len(ops) or delay < 0
            for (core, op_id), delay in external_core_delays.items()
        ):
            raise ValueError("per-core operation external delays must be non-negative and refer to valid endpoints")
        joint_delays = dict(joint_completion_latency_by_core_op or {})
        if any(
            core < 0 or core >= core_count or op_id < 0 or op_id >= len(ops) or delay < 0
            for (core, op_id), delay in joint_delays.items()
        ):
            raise ValueError("per-core operation joint delays must be non-negative and refer to valid endpoints")
        self.ops = ops
        self.core_count = core_count
        self.sa_count = sa_count
        self.weight_bank_base = weight_bank_base
        self.weight_banks = weight_banks
        self.engine_slots = {"sa": sa_count, "vec": 1, "dma": 1}
        self.delivery = delivery
        self.dram_bpc = dram_bytes_per_cycle
        self.noc_bpc = noc_bytes_per_cycle
        self.dma_bpc = dma_bytes_per_cycle
        self.leaf_fifo_kib = leaf_fifo_kib
        self.fifo_slots = leaf_fifo_kib // 16
        self.port_model = port_model
        self.dram_arbitration = dram_arbitration
        self.rr_cursor = 0
        self.time = 0
        self.dram_busy_until = 0
        self.dram_busy_cycles = 0
        self.dram_weight_bytes = 0
        self.dram_x_bytes = 0
        self.dram_state_read_bytes = 0
        self.dram_kv_read_bytes = 0
        self.dram_write_bytes = 0
        self.write_bytes_by_kind: dict[str, int] = defaultdict(int)
        self.noc_leaf_bytes = 0
        self.fifo_throttle_cycles = 0
        self.shared_weight_operations = 0
        self.unicast_weight_operations = 0
        self.noc_completion_latency_by_core_op = noc_delays
        self.external_completion_latency_by_op = external_delays
        self.external_completion_latency_by_core_op = external_core_delays
        self.joint_completion_latency_by_core_op = joint_delays
        self.collect_trace = collect_trace
        self.trace_events: list[dict[str, Any]] = []

        qk_consumers: dict[int, int] = {}
        solve_by_job = {
            (_layer_key(op), *_job_key(op)): op["id"]
            for op in ops
            if op["kind"] == "solve"
        }
        job_consumers: dict[int, list[int]] = {}
        for op in ops:
            if op["kind"] == "a_decay":
                qk_deps = [dep for dep in op["deps"] if ops[dep]["kind"] == "qk"]
                if len(qk_deps) != 1:
                    raise RuntimeError(f"expected one QK dependency for {op['name']}")
                qk_consumers[qk_deps[0]] = qk_consumers.get(qk_deps[0], 0) + 1
            if op["kind"] not in JOB_OUTPUT_KIB:
                continue
            if op["kind"] == "kv_scale":
                job_consumers[op["id"]] = [solve_by_job[(_layer_key(op), *_job_key(op))]]
            else:
                job_consumers[op["id"]] = list(op["succs"])
        self.job_consumers = job_consumers
        self.consumer_to_job_producers: dict[int, list[int]] = defaultdict(list)
        for producer, consumers in job_consumers.items():
            for consumer in consumers:
                self.consumer_to_job_producers[consumer].append(producer)
        self.cores = [
            CoreState(core, ops, qk_consumers, job_consumers)
            for core in range(core_count)
        ]
        for core in self.cores:
            for op_id, degree in enumerate(core.indegree):
                if degree == 0:
                    self._push(core, op_id)

    def _core_order(self) -> list[CoreState]:
        if self.dram_arbitration == "fixed_priority":
            return self.cores
        return [self.cores[(self.rr_cursor + offset) % self.core_count] for offset in range(self.core_count)]

    def _push(self, core: CoreState, op_id: int) -> None:
        op = self.ops[op_id]
        heapq.heappush(core.ready[op["engine"]], op_id)
        core.ready_ids.add(op_id)
        if op["kind"] in WEIGHT_KINDS:
            core.broadcast_ready.add(op_id)

    def _peek(self, core: CoreState, engine: str) -> int | None:
        heap = core.ready[engine]
        while heap and heap[0] in core.started:
            heapq.heappop(heap)
        return heap[0] if heap else None

    def _mark_started(self, core: CoreState, op_id: int) -> None:
        core.started.add(op_id)
        core.ready_ids.discard(op_id)
        core.broadcast_ready.discard(op_id)

    def _job_plan(self, core: CoreState, op: dict[str, Any]) -> tuple[JobPlan | None, str | None]:
        if op["kind"] == "qk":
            if core.qk_used >= 2:
                return None, "qk_credit"
            return None, None
        if op.get("external", False):
            return None, None
        job = _job_key(op)
        new_job = job not in core.active_jobs
        if new_job and len(core.active_jobs) >= 2:
            return None, "job_credit"
        plan = core.allocator.plan(job, op, new_job)
        if plan is None:
            return None, "job_bank_capacity"
        return plan, None

    def _local_ports(
        self,
        core: CoreState,
        op: dict[str, Any],
        job_plan: JobPlan | None,
    ) -> list[tuple[tuple[Any, ...], int, int, str]]:
        requirements: list[tuple[tuple[Any, ...], int, int, str]] = []
        kind = op["kind"]

        def fixed(bank: int) -> tuple[Any, ...]:
            return "fixed", core.core, bank

        if kind in {"qk", "a_decay"}:
            requirements.append((fixed(qk_bank(6)), 0 if kind == "qk" else 16, 16 if kind == "qk" else 0, "qk_port"))
        if kind in {"kc_state", "qd_state"}:
            requirements.append((("state", core.core, _job_key(op)[0]), 64, 0, "state_port"))
        if kind == "state_epilogue":
            requirements.append((("state", core.core, _job_key(op)[0]), 64, 64, "state_port"))
        if kind == "output_add" and op.get("fused_yg_gate", False):
            head, chunk = _job_key(op)
            requirements.append((fixed(yg_address(head, chunk)["bank"]), 0, YG_CHUNK_KIB, "yg_port"))
        if kind == "out_projection":
            tile = op["output_tile"]
            staging = out_staging_address(tile, 6)
            for bank in range(40, 48):
                requirements.append((fixed(bank), YG_READ_KIB_PER_OUT_TILE // 8, 0, "yg_port"))
            refill = WEIGHT_READ_KIB_PER_OUT_TILE if op.get("weight_refill", False) else 0
            requirements.append((fixed(48), WEIGHT_READ_KIB_PER_OUT_TILE, refill, "weight_port"))
            requirements.append((fixed(staging["bank"]), 0, OUT_TILE_KIB, "out_staging_port"))
        if kind == "out_residual":
            tile = op["output_tile"]
            staging = out_staging_address(tile, 6)
            requirements.append((fixed(x_output_address(tile)["bank"]), OUT_TILE_KIB, OUT_TILE_KIB, "x_port"))
            requirements.append((fixed(staging["bank"]), OUT_TILE_KIB, 0, "out_staging_port"))
        for traffic in op.get("extra_port_traffic", []):
            bank = traffic["bank"]
            if bank == self.weight_bank_base:
                # P64 can distribute a shared weight stream over independent
                # physical banks without changing DRAM/NoC/DMA traffic.
                bank = self.weight_banks[op["id"] % len(self.weight_banks)]
            requirements.append((fixed(bank), traffic["read_kib"], traffic["write_kib"], traffic["reason"]))
        if job_plan is not None:
            for bank, read, write, reason in job_plan.ports:
                requirements.append((("job", core.core, *bank[1:]), read, write, reason))
        combined: dict[tuple[tuple[Any, ...], str], list[int]] = {}
        for bank, read, write, reason in requirements:
            totals = combined.setdefault((bank, reason), [0, 0])
            totals[0] += read
            totals[1] += write
        return [(bank, read, write, reason) for (bank, reason), (read, write) in combined.items()]

    def _port_cycles(self, read_kib: float, write_kib: float) -> int:
        transactions = read_kib + write_kib if self.port_model == "1rw" else max(read_kib, write_kib)
        return ceil(transactions * 1024 / BANK_BYTES_PER_CYCLE)

    def _external_transfer_cycles(self, op: dict[str, Any]) -> tuple[int, int]:
        bytes_total = op.get("external_transfer_kib", 0) * 1024
        if not bytes_total:
            return 0, 0
        producer = min(self.dram_bpc, self.noc_bpc, self.dma_bpc)
        unconstrained = ceil(bytes_total / producer)
        if op["kind"] not in WEIGHT_KINDS and op["kind"] != "lm_head":
            return unconstrained, 0
        # Linear weights are consumed over their continuous K dimension.  A
        # one-slot FIFO alternates produce/consume; two slots overlap them and
        # throttle the faster side through credit backpressure.
        consumer = op.get(
            "weight_consumer_bytes_per_cycle",
            bytes_total / op.get("weight_k_dim", 4096),
        )
        if self.fifo_slots >= 2:
            effective = min(producer, consumer)
        else:
            effective = 1 / (1 / producer + 1 / consumer)
        transfer = ceil(bytes_total / effective)
        return transfer, max(0, transfer - unconstrained)

    def _external_free(self, core: CoreState, op: dict[str, Any]) -> str | None:
        if not op.get("external_transfer_kib", 0):
            return None
        if self.dram_busy_until > self.time:
            return "dram"
        if core.noc_busy_until > self.time:
            return "noc"
        if core.dma_stream_busy_until > self.time:
            return "dma"
        return None

    def _operation_service(
        self,
        op: dict[str, Any],
        ports: list[tuple[tuple[Any, ...], int, int, str]],
        core_id: int | None = None,
    ) -> int:
        transfer, _ = self._external_transfer_cycles(op)
        completion = transfer
        if transfer and core_id is not None:
            completion += self.noc_completion_latency_by_core_op.get((core_id, op["id"]), 0)
            completion += self.external_completion_latency_by_core_op.get(
                (core_id, op["id"]), self.external_completion_latency_by_op.get(op["id"], 0)
            )
            completion += self.joint_completion_latency_by_core_op.get((core_id, op["id"]), 0)
        service = max(op["duration"], completion)
        for _, read, write, _ in ports:
            service = max(service, self._port_cycles(read, write))
        return service

    def _admit_job(self, core: CoreState, op: dict[str, Any], plan: JobPlan | None) -> None:
        if op["kind"] == "qk":
            core.qk_used += 1
            core.peak_qk = max(core.peak_qk, core.qk_used)
        elif not op.get("external", False):
            job = _job_key(op)
            if job not in core.active_jobs:
                core.active_jobs[job] = 0
                core.job_input_kib[job] = JOB_RESIDENT_KIB
                core.job_decay_kib[job] = PAIRWISE_DECAY_KIB
                core.job_decay_remaining[job] = 2
                core.job_control_remaining[job] = 2
                core.job_k_remaining[job] = 2
                core.peak_jobs = max(core.peak_jobs, len(core.active_jobs))
            if op["kind"] in JOB_OUTPUT_KIB:
                core.job_transient_kib[job] += JOB_OUTPUT_KIB[op["kind"]]
            if op["kind"] == "solve":
                core.job_staging_kib[job] += SOLVER_STAGING_KIB
            if plan is not None:
                core.allocator.commit(job, plan, op["name"])
        core.peak_scratch_kib = max(
            core.peak_scratch_kib,
            len(core.active_jobs) * 321 + core.qk_used * QK_TILE_KIB,
        )

    def _occupy_external(self, core: CoreState, op: dict[str, Any], service: int, *, shared_broadcast: bool) -> None:
        bytes_total = op.get("external_transfer_kib", 0) * 1024
        if not bytes_total:
            return
        end = self.time + service
        self.dram_busy_until = end
        core.noc_busy_until = end
        core.dma_stream_busy_until = end
        self.dram_busy_cycles += service
        core.noc_busy_cycles += service
        core.dma_stream_busy_cycles += service
        self.noc_leaf_bytes += bytes_total
        if op.get("external_direction", "read") == "write":
            self.dram_write_bytes += bytes_total
            self.write_bytes_by_kind[op["kind"]] += bytes_total
        elif op["kind"] in {"x_load", "lm_head_gather"}:
            self.dram_x_bytes += bytes_total
        elif op["kind"] == "gdn_state_read":
            self.dram_state_read_bytes += bytes_total
        elif op["kind"] == "kv_read":
            self.dram_kv_read_bytes += bytes_total
        else:
            self.dram_weight_bytes += bytes_total
        _, throttle = self._external_transfer_cycles(op)
        self.fifo_throttle_cycles += throttle
        self.rr_cursor = (core.core + 1) % self.core_count

    def _record_start(
        self, core: CoreState, op: dict[str, Any], engine: str, service: int
    ) -> None:
        if not self.collect_trace:
            return
        bytes_total = round(op.get("external_transfer_kib", 0) * 1024)
        transfer, _ = self._external_transfer_cycles(op)
        raw = ceil(bytes_total / min(self.dram_bpc, self.noc_bpc, self.dma_bpc)) if bytes_total else 0
        self.trace_events.append({
            "event": "start", "op_id": op["id"], "cycle": self.time,
            "core": core.core, "engine": engine, "service_cycles": service,
            "raw_transfer_cycles": raw, "leaf_occupancy_cycles": transfer,
            "external_bytes": bytes_total, "activation_bytes": 0,
        })

    def _free_sa_slots(self, core: CoreState) -> list[int]:
        return [slot for slot in range(self.sa_count) if ("sa", slot) not in core.running]

    def _dispatch_broadcast(self) -> bool:
        free_slots = {core.core: self._free_sa_slots(core) for core in self.cores}
        heads = {
            core.core: self._peek(core, "sa")
            for core in self.cores
            if free_slots[core.core]
        }
        for core in self.cores:
            head = heads.get(core.core)
            if head is not None and (
                self.ops[head]["kind"] in BARRIER_KINDS
                or (self.delivery == "broadcast" and self.ops[head]["kind"] in WEIGHT_KINDS)
            ):
                core.broadcast_block_reason = "broadcast_sync"
        if len(heads) != self.core_count:
            return False
        op_ids = set(heads.values())
        if len(op_ids) != 1:
            return False
        op_id = heads[0]
        if op_id is None:
            return False
        op = self.ops[op_id]
        is_barrier = op["kind"] in BARRIER_KINDS
        if not is_barrier and (self.delivery != "broadcast" or op["kind"] not in WEIGHT_KINDS):
            return False
        # A collective barrier must not overtake any active SA operation.  A
        # broadcast weight tile needs only one free SA slot per core; other
        # slots may continue independent private work under the same bank and
        # external-resource contracts.
        if is_barrier and any(len(free_slots[core.core]) != self.sa_count for core in self.cores):
            return False
        bytes_total = op.get("external_transfer_kib", 0) * 1024
        if bytes_total and self.dram_busy_until > self.time:
            for core in self.cores:
                core.broadcast_block_reason = "dram"
            return False
        port_plans: list[list[tuple[tuple[Any, ...], int, int, str]]] = []
        for core in self.cores:
            ports = self._local_ports(core, op, None)
            busy = next(((bank, reason) for bank, _, _, reason in ports if core.bank_busy[bank] > self.time), None)
            external_reason = self._external_free(core, op)
            if busy is not None or external_reason is not None:
                core.broadcast_block_reason = busy[1] if busy is not None else external_reason
                return False
            port_plans.append(ports)
        base_service = self._operation_service(op, port_plans[0])
        services = [
            self._operation_service(op, ports, core.core)
            for core, ports in zip(self.cores, port_plans, strict=True)
        ]
        for core, ports, service in zip(self.cores, port_plans, services, strict=True):
            self._mark_started(core, op_id)
            self._record_start(core, op, "sa", service)
            for bank, *_ in ports:
                core.bank_busy[bank] = self.time + service
            slot = free_slots[core.core][0]
            core.running[("sa", slot)] = (self.time + service, op_id)
            core.busy["sa"] += service
            core.broadcast_block_reason = None
        if not bytes_total:
            return True
        self.shared_weight_operations += 1
        # Shared DRAM read once, then account each leaf delivery separately.
        end = self.time + base_service
        self.dram_busy_until = end
        self.dram_busy_cycles += base_service
        self.dram_weight_bytes += bytes_total
        _, throttle = self._external_transfer_cycles(op)
        self.fifo_throttle_cycles += throttle
        for core in self.cores:
            core.noc_busy_until = end
            core.dma_stream_busy_until = end
            core.noc_busy_cycles += base_service
            core.dma_stream_busy_cycles += base_service
            self.noc_leaf_bytes += bytes_total
        return True

    def _dispatch_private(self, core: CoreState, engine: str, slot: int = 0) -> str | None:
        heap = core.ready[engine]
        skipped: list[int] = []
        selected: int | None = None
        selected_plan: JobPlan | None = None
        selected_ports: list[tuple[tuple[Any, ...], int, int, str]] = []
        block_reason: str | None = None
        while heap:
            op_id = heapq.heappop(heap)
            if op_id in core.started:
                continue
            op = self.ops[op_id]
            if op["kind"] in BARRIER_KINDS or (self.delivery == "broadcast" and op["kind"] in WEIGHT_KINDS):
                skipped.append(op_id)
                block_reason = core.broadcast_block_reason or "broadcast_sync"
                continue
            if op.get("external_transfer_kib", 0):
                external_reason = self._external_free(core, op)
                if external_reason is not None:
                    skipped.append(op_id)
                    block_reason = external_reason
                    continue
            plan, reason = self._job_plan(core, op)
            if reason is not None:
                skipped.append(op_id)
                block_reason = reason
                continue
            ports = self._local_ports(core, op, plan)
            busy = next(((bank, port_reason) for bank, _, _, port_reason in ports if core.bank_busy[bank] > self.time), None)
            if busy is not None:
                skipped.append(op_id)
                block_reason = busy[1]
                continue
            selected, selected_plan, selected_ports = op_id, plan, ports
            break
        for op_id in skipped:
            heapq.heappush(heap, op_id)
        if selected is None:
            return block_reason
        op = self.ops[selected]
        self._mark_started(core, selected)
        self._admit_job(core, op, selected_plan)
        service = self._operation_service(op, selected_ports, core.core)
        self._record_start(core, op, engine, service)
        for bank, *_ in selected_ports:
            core.bank_busy[bank] = self.time + service
        if op.get("external_transfer_kib", 0):
            base_service = self._operation_service(op, selected_ports)
            self._occupy_external(core, op, base_service, shared_broadcast=False)
            if op["kind"] in WEIGHT_KINDS:
                self.unicast_weight_operations += 1
        core.running[(engine, slot)] = (self.time + service, selected)
        core.busy[engine] += service
        core.broadcast_block_reason = None
        return None

    def _complete(self, core: CoreState, engine: str, slot: int, op_id: int) -> None:
        del core.running[(engine, slot)]
        core.done.add(op_id)
        core.end_time = self.time
        op = self.ops[op_id]
        if self.collect_trace:
            self.trace_events.append({
                "event": "finish", "op_id": op_id, "cycle": self.time,
                "core": core.core, "engine": engine,
            })
        if op["kind"] == "a_decay":
            qk_dep = next(dep for dep in op["deps"] if self.ops[dep]["kind"] == "qk")
            core.remaining_qk_consumers[qk_dep] -= 1
            if core.remaining_qk_consumers[qk_dep] == 0:
                core.qk_used -= 1
        if op["kind"] in {"t_decay", "a_decay"}:
            job = _job_key(op)
            core.job_decay_remaining[job] -= 1
            if core.job_decay_remaining[job] == 0:
                core.job_decay_kib[job] -= PAIRWISE_DECAY_KIB
                core.allocator.release(job, "pairwise_decay")
        for producer in self.consumer_to_job_producers.get(op_id, []):
            core.remaining_job_consumers[producer] -= 1
            if core.remaining_job_consumers[producer] == 0:
                producer_op = self.ops[producer]
                job = _job_key(producer_op)
                core.job_transient_kib[job] -= JOB_OUTPUT_KIB[producer_op["kind"]]
                core.allocator.release_output(job, producer_op["kind"])
        if op["kind"] in {"kv_scale", "qd_kd_scale", "solve"}:
            job = _job_key(op)
            if op["kind"] == "kv_scale":
                core.job_input_kib[job] -= 32
                core.allocator.release_input(job, "V")
            if op["kind"] == "qd_kd_scale":
                core.job_input_kib[job] -= 32
                core.allocator.release_input(job, "Q")
            if op["kind"] in {"kv_scale", "qd_kd_scale"}:
                core.job_k_remaining[job] -= 1
                if core.job_k_remaining[job] == 0:
                    core.job_input_kib[job] -= 32
                    core.allocator.release_input(job, "K")
            if op["kind"] in {"solve", "qd_kd_scale"}:
                core.job_control_remaining[job] -= 1
                if core.job_control_remaining[job] == 0:
                    core.job_input_kib[job] -= 1
                    core.allocator.release_input(job, "control")
        if op["kind"] == "solve":
            job = _job_key(op)
            core.job_staging_kib[job] -= SOLVER_STAGING_KIB
            core.allocator.release(job, "solve_staging")
        if op["kind"] in {"state_epilogue", "output_add"}:
            job = _job_key(op)
            core.active_jobs[job] += 1
            if core.active_jobs[job] == 2:
                del core.active_jobs[job]
                core.allocator.release_job(job)
        for succ in op["succs"]:
            core.indegree[succ] -= 1
            if core.indegree[succ] == 0:
                self._push(core, succ)

    def run(self) -> dict[str, Any]:
        target = self.core_count * len(self.ops)
        while sum(len(core.done) for core in self.cores) < target:
            for core in self.cores:
                core.broadcast_block_reason = None
            self._dispatch_broadcast()
            blocked: dict[tuple[int, str, int], str | None] = {}
            for core in self._core_order():
                for engine in ("sa", "vec", "dma"):
                    for slot in range(self.engine_slots[engine]):
                        if (engine, slot) in core.running:
                            continue
                        blocked[(core.core, engine, slot)] = self._dispatch_private(core, engine, slot)
            if not any(core.running for core in self.cores):
                details = {
                    (core.core, engine): self._peek(core, engine)
                    for core in self.cores
                    for engine in ("sa", "vec", "dma")
                    if self._peek(core, engine) is not None
                }
                raise RuntimeError(f"global deadlock at cycle {self.time}; ready={details}; blocked={blocked}")
            next_time = min(
                end
                for core in self.cores
                for end, _ in core.running.values()
            )
            delta = next_time - self.time
            for core in self.cores:
                for engine in ("sa", "vec", "dma"):
                    for slot in range(self.engine_slots[engine]):
                        reason = blocked.get((core.core, engine, slot))
                        if (engine, slot) not in core.running and reason is not None:
                            core.stall[f"{engine}_{reason}"] += delta
            self.time = next_time
            for core in self.cores:
                completed = [
                    (engine, slot, op_id)
                    for (engine, slot), (end, op_id) in core.running.items()
                    if end == self.time
                ]
                for engine, slot, op_id in completed:
                    self._complete(core, engine, slot, op_id)

        per_core = []
        for core in self.cores:
            assert not core.active_jobs and core.qk_used == 0
            assert all(value == 0 for value in core.job_input_kib.values())
            assert all(value == 0 for value in core.job_decay_kib.values())
            assert all(value == 0 for value in core.job_k_remaining.values())
            assert all(value == 0 for value in core.job_transient_kib.values())
            assert all(value == 0 for value in core.job_staging_kib.values())
            assert not core.allocator.active
            per_core.append(
                {
                    "core": core.core,
                    "completion_cycle": core.end_time,
                    "sa_busy_cycles": core.busy["sa"],
                    "vector_busy_cycles": core.busy["vec"],
                    "dma_busy_cycles": core.busy["dma"],
                    "noc_leaf_busy_cycles": core.noc_busy_cycles,
                    "dma_stream_busy_cycles": core.dma_stream_busy_cycles,
                    "job_address_live_peak_kib": core.allocator.summary()["job_address_live_peak_kib"],
                    "peak_jobs": core.peak_jobs,
                    "peak_qk_tiles": core.peak_qk,
                    "stall_cycles": dict(core.stall),
                }
            )
        stall_totals: dict[str, int] = defaultdict(int)
        for core in self.cores:
            for reason, cycles in core.stall.items():
                stall_totals[reason] += cycles
        return {
            "makespan_cycles_per_gdn_layer": self.time,
            "core_count": self.core_count,
            "sa_count_per_core": self.sa_count,
            "weight_bank_base": self.weight_bank_base,
            "weight_banks": list(self.weight_banks),
            "delivery": self.delivery,
            "dram_bytes_per_cycle": self.dram_bpc,
            "aggregate_dram_gbps": self.dram_bpc / 2,  # decimal GB/s at 500 MHz
            "noc_bytes_per_cycle_per_core": self.noc_bpc,
            "dma_bytes_per_cycle_per_core": self.dma_bpc,
            "leaf_fifo_kib_per_core": self.leaf_fifo_kib,
            "leaf_fifo_slots": self.fifo_slots,
            "port_model": self.port_model,
            "dram_arbitration": self.dram_arbitration,
            "noc_completion_latency_by_core_op": [
                {"core": core, "op_id": op_id, "delay_cycles": delay}
                for (core, op_id), delay in sorted(self.noc_completion_latency_by_core_op.items())
                if delay
            ],
            "external_completion_latency_by_op": {
                op_id: delay for op_id, delay in sorted(self.external_completion_latency_by_op.items())
                if delay
            },
            "external_completion_latency_by_core_op": [
                {"core": core, "op_id": op_id, "delay_cycles": delay}
                for (core, op_id), delay in sorted(self.external_completion_latency_by_core_op.items())
                if delay
            ],
            "joint_completion_latency_by_core_op": [
                {"core": core, "op_id": op_id, "delay_cycles": delay}
                for (core, op_id), delay in sorted(self.joint_completion_latency_by_core_op.items())
                if delay
            ],
            "trace_events": self.trace_events,
            "operation_count": target,
            "shared_weight_operations": self.shared_weight_operations,
            "unicast_weight_operations": self.unicast_weight_operations,
            "dram_weight_bytes": self.dram_weight_bytes,
            "dram_x_bytes": self.dram_x_bytes,
            "dram_state_read_bytes": self.dram_state_read_bytes,
            "dram_kv_read_bytes": self.dram_kv_read_bytes,
            "dram_write_bytes": self.dram_write_bytes,
            "write_bytes_by_kind": dict(self.write_bytes_by_kind),
            "dram_read_bytes": (
                self.dram_weight_bytes
                + self.dram_x_bytes
                + self.dram_state_read_bytes
                + self.dram_kv_read_bytes
            ),
            "dram_total_bytes": (
                self.dram_weight_bytes
                + self.dram_x_bytes
                + self.dram_state_read_bytes
                + self.dram_kv_read_bytes
                + self.dram_write_bytes
            ),
            "noc_leaf_bytes": self.noc_leaf_bytes,
            "dram_busy_cycles": self.dram_busy_cycles,
            "dram_utilization": self.dram_busy_cycles / self.time,
            "fifo_throttle_cycles": self.fifo_throttle_cycles,
            "stall_cycles_total": dict(stall_totals),
            "per_core": per_core,
        }


def schedule_global_gdn(
    ops: list[dict[str, Any]],
    **kwargs: Any,
) -> dict[str, Any]:
    return GlobalGDNScheduler(ops, **kwargs).run()
