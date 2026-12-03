"""Operation-level scheduler for heterogeneous N/head-partitioned D cores (P44).

Unlike the P37/P40 homogeneous broadcast scheduler, every operation has one
owner core and global cross-core dependencies.  Shared DRAM is occupied only
for its raw transfer; D-tree compute and consumer-limited NoC leaf service can
overlap DRAM transfers owned by other cores.  This distinction is essential:
occupying DRAM for an entire max(compute, transfer) operation would artificially
serialize independent N slices.

Timing remains an operation-level proxy.  It is not beat-level NoC, RTL or
command-level DRAM simulation.
"""
from __future__ import annotations

from collections import defaultdict
import heapq
from math import ceil
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    BANK_BYTES_PER_CYCLE,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import (
    ACTIVATION_KIND,
    LINEAR_KINDS,
)


class PartitionCore:
    def __init__(self, core: int) -> None:
        self.core = core
        self.ready: dict[str, list[int]] = {"sa": [], "vec": [], "dma": []}
        self.started: set[int] = set()
        self.done: set[int] = set()
        self.running: dict[str, tuple[int, int]] = {}
        self.busy = {"sa": 0, "vec": 0, "dma": 0}
        self.stall: dict[str, int] = defaultdict(int)
        self.bank_busy: dict[tuple[Any, ...], int] = defaultdict(int)
        self.noc_busy_until = 0
        self.dma_busy_until = 0
        self.noc_busy_cycles = 0
        self.dma_busy_cycles = 0
        self.end_time = 0


class GlobalDTreePartitionScheduler:
    def __init__(
        self,
        ops: list[dict[str, Any]],
        core_count: int,
        dram_bytes_per_cycle: int = 128,
        noc_bytes_per_cycle: int = 256,
        dma_bytes_per_cycle: int = 256,
        activation_bytes_per_cycle: int = 256,
        leaf_fifo_kib: int = 32,
        port_model: str = "1r1w",
        noc_completion_latency_cycles: int = 0,
        noc_completion_latency_by_op: dict[int, int] | None = None,
        external_completion_latency_by_op: dict[int, int] | None = None,
        collect_trace: bool = False,
    ) -> None:
        if core_count not in {1, 2, 4, 8, 12, 16}:
            raise ValueError("D core count must be 1, 2, 4, 8, 12 or 16")
        if min(
            dram_bytes_per_cycle,
            noc_bytes_per_cycle,
            dma_bytes_per_cycle,
            activation_bytes_per_cycle,
        ) < 1:
            raise ValueError("bandwidths must be positive")
        if leaf_fifo_kib not in {16, 32, 48, 64}:
            raise ValueError("leaf FIFO must contain one to four 16-KiB slots")
        if port_model not in {"1rw", "1r1w"}:
            raise ValueError("port model must be 1rw or 1r1w")
        if noc_completion_latency_cycles < 0:
            raise ValueError("NoC completion latency must be non-negative")
        op_delays = dict(noc_completion_latency_by_op or {})
        if any(op_id < 0 or op_id >= len(ops) or delay < 0 for op_id, delay in op_delays.items()):
            raise ValueError("per-operation NoC completion delays must be non-negative and refer to valid ops")
        external_delays = dict(external_completion_latency_by_op or {})
        if any(op_id < 0 or op_id >= len(ops) or delay < 0 for op_id, delay in external_delays.items()):
            raise ValueError("per-operation external completion delays must be non-negative and refer to valid ops")
        if sorted(op["id"] for op in ops) != list(range(len(ops))):
            raise ValueError("operation IDs must be contiguous")
        if any(op.get("core", 0) >= core_count for op in ops):
            raise ValueError("operation owner exceeds core count")
        self.ops = ops
        self.core_count = core_count
        self.dram_bpc = dram_bytes_per_cycle
        self.noc_bpc = noc_bytes_per_cycle
        self.dma_bpc = dma_bytes_per_cycle
        self.activation_bpc = activation_bytes_per_cycle
        self.fifo_slots = leaf_fifo_kib // 16
        self.leaf_fifo_kib = leaf_fifo_kib
        self.port_model = port_model
        self.noc_completion_latency_cycles = noc_completion_latency_cycles
        self.noc_completion_latency_by_op = op_delays
        self.external_completion_latency_by_op = external_delays
        self.trace_events: list[dict[str, Any]] = []
        self.collect_trace = collect_trace
        self.cores = [PartitionCore(core) for core in range(core_count)]
        self.indegree = [len(op["deps"]) for op in ops]
        self.time = 0
        self.rr_cursor = 0
        self.dram_busy_until = 0
        self.activation_busy_until = 0
        self.dram_busy_cycles = 0
        self.activation_busy_cycles = 0
        self.dram_weight_bytes = 0
        self.dram_x_bytes = 0
        self.dram_state_read_bytes = 0
        self.dram_kv_read_bytes = 0
        self.dram_write_bytes = 0
        self.write_bytes_by_kind: dict[str, int] = defaultdict(int)
        self.noc_external_bytes = 0
        self.noc_activation_bytes = 0
        self.shared_activation_read_bytes = 0
        self.shared_activation_write_bytes = 0
        self.shared_activation_bank_read_bytes: dict[str, int] = defaultdict(int)
        self.shared_activation_bank_write_bytes: dict[str, int] = defaultdict(int)
        self.fifo_throttle_cycles = 0
        for op_id, degree in enumerate(self.indegree):
            if degree == 0:
                self._push(op_id)

    def _push(self, op_id: int) -> None:
        op = self.ops[op_id]
        core = self.cores[op.get("core", 0)]
        heapq.heappush(core.ready[op["engine"]], op_id)

    def _peek(self, core: PartitionCore, engine: str) -> int | None:
        heap = core.ready[engine]
        while heap and heap[0] in core.started:
            heapq.heappop(heap)
        return heap[0] if heap else None

    def _port_cycles(self, read_kib: float, write_kib: float) -> int:
        transactions = read_kib + write_kib if self.port_model == "1rw" else max(read_kib, write_kib)
        return ceil(transactions * 1024 / BANK_BYTES_PER_CYCLE)

    def _local_ports(self, core: PartitionCore, op: dict[str, Any]) -> list[tuple[tuple[Any, ...], int, int]]:
        return [
            (("fixed", core.core, traffic["bank"]), traffic["read_kib"], traffic["write_kib"])
            for traffic in op.get("extra_port_traffic", [])
        ]

    def _timing(self, op: dict[str, Any], ports: list[tuple[tuple[Any, ...], int, int]]) -> dict[str, int]:
        port_service = max(
            (self._port_cycles(read, write) for _, read, write in ports),
            default=0,
        )
        external_bytes = round(op.get("external_transfer_kib", 0) * 1024)
        activation_bytes = round(op.get("activation_transfer_kib", 0) * 1024)
        raw = 0
        leaf = 0
        if external_bytes:
            producer = min(self.dram_bpc, self.noc_bpc, self.dma_bpc)
            raw = ceil(external_bytes / producer)
            leaf = raw
            if op["kind"] in LINEAR_KINDS:
                consumer = op.get(
                    "weight_consumer_bytes_per_cycle",
                    external_bytes / op.get("weight_k_dim", 4096),
                )
                if self.fifo_slots >= 2:
                    effective = min(producer, consumer)
                else:
                    effective = 1 / (1 / producer + 1 / consumer)
                leaf = ceil(external_bytes / effective)
        elif activation_bytes:
            raw = ceil(activation_bytes / min(self.activation_bpc, self.noc_bpc))
            leaf = raw
        completion = leaf + self.noc_completion_latency_cycles + self.noc_completion_latency_by_op.get(op["id"], 0) + self.external_completion_latency_by_op.get(op["id"], 0) if external_bytes or activation_bytes else leaf
        return {
            "raw": raw,
            "leaf": leaf,
            "service": max(op["duration"], completion, port_service),
            "external_bytes": external_bytes,
            "activation_bytes": activation_bytes,
        }

    def _blocked_reason(
        self,
        core: PartitionCore,
        op: dict[str, Any],
        ports: list[tuple[tuple[Any, ...], int, int]],
    ) -> str | None:
        if op.get("external_transfer_kib", 0):
            if self.dram_busy_until > self.time:
                return "dram"
            if core.noc_busy_until > self.time:
                return "noc"
            if core.dma_busy_until > self.time:
                return "dma"
        if op["kind"] == ACTIVATION_KIND:
            if self.activation_busy_until > self.time:
                return "activation_noc"
            if core.noc_busy_until > self.time:
                return "noc"
        for bank, _, _ in ports:
            if core.bank_busy[bank] > self.time:
                return "local_bank"
        return None

    def _account_external(self, core: PartitionCore, op: dict[str, Any], timing: dict[str, int]) -> None:
        bytes_total = timing["external_bytes"]
        raw = timing["raw"]
        leaf = timing["leaf"]
        self.dram_busy_until = self.time + raw
        self.dram_busy_cycles += raw
        core.noc_busy_until = self.time + leaf
        core.dma_busy_until = self.time + leaf
        core.noc_busy_cycles += leaf
        core.dma_busy_cycles += leaf
        self.noc_external_bytes += bytes_total
        self.fifo_throttle_cycles += leaf - raw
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

    def _dispatch(self, core: PartitionCore, engine: str) -> str | None:
        heap = core.ready[engine]
        skipped: list[int] = []
        selected: int | None = None
        selected_ports: list[tuple[tuple[Any, ...], int, int]] = []
        block_reason: str | None = None
        while heap:
            op_id = heapq.heappop(heap)
            if op_id in core.started:
                continue
            op = self.ops[op_id]
            ports = self._local_ports(core, op)
            reason = self._blocked_reason(core, op, ports)
            if reason is not None:
                skipped.append(op_id)
                block_reason = reason
                continue
            selected = op_id
            selected_ports = ports
            break
        for op_id in skipped:
            heapq.heappush(heap, op_id)
        if selected is None:
            return block_reason
        op = self.ops[selected]
        timing = self._timing(op, selected_ports)
        core.started.add(selected)
        if self.collect_trace:
            self.trace_events.append({
                "event": "start",
                "op_id": selected,
                "cycle": self.time,
                "core": core.core,
                "engine": engine,
                "service_cycles": timing["service"],
                "raw_transfer_cycles": timing["raw"],
                "leaf_occupancy_cycles": timing["leaf"],
                "external_bytes": timing["external_bytes"],
                "activation_bytes": timing["activation_bytes"],
            })
        for bank, *_ in selected_ports:
            core.bank_busy[bank] = self.time + timing["service"]
        if timing["external_bytes"]:
            self._account_external(core, op, timing)
        elif timing["activation_bytes"]:
            raw = timing["raw"]
            self.activation_busy_until = self.time + raw
            self.activation_busy_cycles += raw
            core.noc_busy_until = self.time + raw
            core.noc_busy_cycles += raw
            self.noc_activation_bytes += timing["activation_bytes"]
            bank_bytes = op.get("shared_bank_bytes", {})
            if bank_bytes:
                assert sum(bank_bytes.values()) == timing["activation_bytes"]
                # A single serialized 256-B/cycle transport is slower than the
                # striped bank service and prevents same-cycle shared R/W.
                direction = op.get("activation_direction", "read")
                if direction == "write":
                    self.shared_activation_write_bytes += timing["activation_bytes"]
                    for bank, count in bank_bytes.items():
                        self.shared_activation_bank_write_bytes[bank] += count
                else:
                    self.shared_activation_read_bytes += timing["activation_bytes"]
                    for bank, count in bank_bytes.items():
                        self.shared_activation_bank_read_bytes[bank] += count
        core.running[engine] = (self.time + timing["service"], selected)
        core.busy[engine] += timing["service"]
        self.rr_cursor = (core.core + 1) % self.core_count
        return None

    def _complete(self, core: PartitionCore, engine: str, op_id: int) -> None:
        del core.running[engine]
        core.done.add(op_id)
        core.end_time = self.time
        if self.collect_trace:
            self.trace_events.append({
                "event": "finish", "op_id": op_id, "cycle": self.time,
                "core": core.core, "engine": engine,
            })
        for succ in self.ops[op_id]["succs"]:
            self.indegree[succ] -= 1
            if self.indegree[succ] == 0:
                self._push(succ)

    def _next_time(self) -> int | None:
        candidates = [end for core in self.cores for end, _ in core.running.values() if end > self.time]
        candidates.extend(
            value for value in (self.dram_busy_until, self.activation_busy_until) if value > self.time
        )
        for core in self.cores:
            candidates.extend(value for value in (core.noc_busy_until, core.dma_busy_until) if value > self.time)
            candidates.extend(value for value in core.bank_busy.values() if value > self.time)
        return min(candidates) if candidates else None

    def run(self) -> dict[str, Any]:
        completed = 0
        while completed < len(self.ops):
            blocked: dict[tuple[int, str], str | None] = {}
            order = [self.cores[(self.rr_cursor + offset) % self.core_count] for offset in range(self.core_count)]
            for core in order:
                for engine in ("sa", "vec", "dma"):
                    if engine not in core.running:
                        blocked[(core.core, engine)] = self._dispatch(core, engine)
            # Resource releases are events too: another core may claim DRAM as
            # soon as its raw transfer ends, even while the first core computes.
            next_time = self._next_time()
            if next_time is None:
                details = {
                    (core.core, engine): self._peek(core, engine)
                    for core in self.cores
                    for engine in ("sa", "vec", "dma")
                    if self._peek(core, engine) is not None
                }
                raise RuntimeError(f"partition deadlock at cycle {self.time}; ready={details}; blocked={blocked}")
            delta = next_time - self.time
            for core in self.cores:
                for engine in ("sa", "vec", "dma"):
                    reason = blocked.get((core.core, engine))
                    if engine not in core.running and reason is not None:
                        core.stall[f"{engine}_{reason}"] += delta
            self.time = next_time
            for core in self.cores:
                endings = [(engine, op_id) for engine, (end, op_id) in core.running.items() if end == self.time]
                for engine, op_id in endings:
                    self._complete(core, engine, op_id)
                    completed += 1

        per_core = [
            {
                "core": core.core,
                "completion_cycle": core.end_time,
                "sa_busy_cycles": core.busy["sa"],
                "vector_busy_cycles": core.busy["vec"],
                "dma_busy_cycles": core.busy["dma"],
                "noc_leaf_busy_cycles": core.noc_busy_cycles,
                "dma_stream_busy_cycles": core.dma_busy_cycles,
                "operation_count": len(core.done),
                "mac_count": sum(self.ops[op_id].get("mac_count", 0) for op_id in core.done),
                "stall_cycles": dict(core.stall),
            }
            for core in self.cores
        ]
        stall_totals: dict[str, int] = defaultdict(int)
        for core in self.cores:
            for reason, cycles in core.stall.items():
                stall_totals[reason] += cycles
        dram_read = self.dram_weight_bytes + self.dram_x_bytes + self.dram_state_read_bytes + self.dram_kv_read_bytes
        return {
            "makespan_cycles_per_gdn_layer": self.time,
            "core_count": self.core_count,
            "delivery": "n_head_partition",
            "dram_bytes_per_cycle": self.dram_bpc,
            "aggregate_dram_gbps": self.dram_bpc / 2,
            "noc_bytes_per_cycle_per_core": self.noc_bpc,
            "dma_bytes_per_cycle_per_core": self.dma_bpc,
            "activation_bytes_per_cycle_shared": self.activation_bpc,
            "leaf_fifo_kib_per_core": self.leaf_fifo_kib,
            "port_model": self.port_model,
            "noc_completion_latency_cycles": self.noc_completion_latency_cycles,
            "noc_completion_latency_by_op": {
                op_id: delay for op_id, delay in sorted(self.noc_completion_latency_by_op.items()) if delay
            },
            "external_completion_latency_by_op": {
                op_id: delay for op_id, delay in sorted(self.external_completion_latency_by_op.items()) if delay
            },
            "trace_events": self.trace_events,
            "operation_count": len(self.ops),
            "dram_weight_bytes": self.dram_weight_bytes,
            "dram_x_bytes": self.dram_x_bytes,
            "dram_state_read_bytes": self.dram_state_read_bytes,
            "dram_kv_read_bytes": self.dram_kv_read_bytes,
            "dram_write_bytes": self.dram_write_bytes,
            "write_bytes_by_kind": dict(self.write_bytes_by_kind),
            "dram_read_bytes": dram_read,
            "dram_total_bytes": dram_read + self.dram_write_bytes,
            "noc_external_bytes": self.noc_external_bytes,
            "noc_activation_bytes": self.noc_activation_bytes,
            "noc_leaf_bytes": self.noc_external_bytes + self.noc_activation_bytes,
            "shared_activation_read_bytes": self.shared_activation_read_bytes,
            "shared_activation_write_bytes": self.shared_activation_write_bytes,
            "shared_activation_bank_read_bytes": dict(self.shared_activation_bank_read_bytes),
            "shared_activation_bank_write_bytes": dict(self.shared_activation_bank_write_bytes),
            "dram_busy_cycles": self.dram_busy_cycles,
            "dram_utilization": self.dram_busy_cycles / self.time,
            "activation_noc_busy_cycles": self.activation_busy_cycles,
            "activation_noc_utilization": self.activation_busy_cycles / self.time,
            "fifo_throttle_cycles": self.fifo_throttle_cycles,
            "stall_cycles_total": dict(stall_totals),
            "completion_spread_cycles": max(core.end_time for core in self.cores)
            - min(core.end_time for core in self.cores),
            "per_core": per_core,
        }


def schedule_dtree_partition(ops: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    return GlobalDTreePartitionScheduler(ops, **kwargs).run()
