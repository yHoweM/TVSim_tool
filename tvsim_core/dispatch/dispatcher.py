"""End-to-end dispatcher for lowered DiT blocks and Cache-DiT paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tvsim_core.arch.pe_array import PEArray
from tvsim_core.arch.pe_backends import ScaleSimConfig, make_pe_backend
from tvsim_core.arch.register_file import RegisterFile
from tvsim_core.arch.sram import BankedSRAM
from tvsim_core.arch.vector_pipeline import VectorPipeline
from tvsim_core.ir_generator.ir import WorkloadIR
from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.interface import MemoryRequest, MemorySpace, TrafficClass
from tvsim_core.memory.router import MemoryRouter
from tvsim_core.dispatch.cache_dit import CacheDiTConfig, CacheDiTRuntime, CacheExecution, CachePath
from tvsim_core.dispatch.cache_state import CacheTensorRef
from tvsim_core.dispatch.decision import ReplayDecisionProvider
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.dispatch.tile_event_executor import BufferBinding, TileEventExecutor
from tvsim_core.dispatch.streaming_residency import StreamingResidencyManager
from tvsim_core.lowering.task_memory import BufferKind
from tvsim_core.engine.event import Accepted, EventPriority
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.engine.deterministic_cycle_skip import (
    CycleSkipRejected,
    capture_cycle_boundary,
    fast_forward_cycles,
)
from tvsim_core.engine.trace import TraceRecord
from tvsim_core.ir_generator.tiny_dit import DTYPE_BYTES, TinyDiTConfig, build_tiny_dit_block, load_tiny_dit
from tvsim_core.ir_generator.wan import WanConfig, build_wan_block


@dataclass(frozen=True)
class DispatchResult:
    makespan_ps: int
    busy_ps_by_resource: dict[str, int]
    memory_bytes: int
    gemm_memory_bytes: int
    vector_memory_bytes: int
    cache_memory_bytes: int
    sram_memory_bytes: int
    gemm_macs: int
    vector_elements: int
    executed_blocks_by_state: dict[str, int]
    operator_executions: dict[str, int]
    cache_executions: tuple[CacheExecution, ...]
    trace_records: tuple[TraceRecord, ...]
    block_workloads: tuple[WorkloadIR, ...]
    operator_timing: dict[str, tuple[int, int]] = field(default_factory=dict)
    memory_bytes_by_space: dict[str, dict[str, int]] = field(default_factory=dict)
    local_sram_read_bytes: int = 0
    local_sram_write_bytes: int = 0
    rf_read_bytes: int = 0
    rf_write_bytes: int = 0
    weight_buffer_read_bytes: int = 0
    weight_buffer_write_bytes: int = 0
    vector_ops_by_opcode: dict[str, int] = field(default_factory=dict)
    explicit_block_executions: int = 0
    cycle_skipped_block_executions: int = 0
    naive_stale_hit_executions: int = 0
    naive_stale_tensor_loads: int = 0

    @property
    def total_busy_ps(self) -> int:
        """Resource busy-time sum; intentionally not an alias for makespan."""

        return sum(self.busy_ps_by_resource.values())


class _TraceMarker:
    name = "dispatcher"

    def on_event(self, event: Any, kernel: EventKernel) -> None:
        # Marker events exist only to make parent/operator identity replayable.
        return None

    def snapshot(self) -> dict[str, Any]:
        return {}


@dataclass
class _RunAccumulator:
    now_ps: int = 0
    memory_bytes: int = 0
    gemm_memory_bytes: int = 0
    vector_memory_bytes: int = 0
    cache_memory_bytes: int = 0
    sram_memory_bytes: int = 0
    gemm_macs: int = 0
    vector_elements: int = 0
    pe_busy_ps: int = 0
    vector_busy_ps: int = 0
    memory_busy_ps: int = 0
    local_sram_read_bytes: int = 0
    local_sram_write_bytes: int = 0
    rf_read_bytes: int = 0
    rf_write_bytes: int = 0
    weight_buffer_read_bytes: int = 0
    weight_buffer_write_bytes: int = 0
    vector_ops_by_opcode: dict[str, int] = field(default_factory=dict)
    memory_bytes_by_space: dict[str, dict[str, int]] = field(
        default_factory=lambda: {"HB-WMEM": {"read": 0, "write": 0}, "LPDDR5": {"read": 0, "write": 0}, "GLOBAL_SRAM": {"read": 0, "write": 0}}
    )
    per_core_pe_busy_ps: list[int] = field(default_factory=list)
    per_core_vector_busy_ps: list[int] = field(default_factory=list)

    def add_space_bytes(self, space: MemorySpace, size_bytes: int, is_write: bool) -> None:
        key = "write" if is_write else "read"
        bucket = self.memory_bytes_by_space.setdefault(space.value, {"read": 0, "write": 0})
        bucket[key] += size_bytes


_ACCUMULATOR_SCALARS = (
    "now_ps",
    "memory_bytes",
    "gemm_memory_bytes",
    "vector_memory_bytes",
    "cache_memory_bytes",
    "sram_memory_bytes",
    "gemm_macs",
    "vector_elements",
    "pe_busy_ps",
    "vector_busy_ps",
    "memory_busy_ps",
    "local_sram_read_bytes",
    "local_sram_write_bytes",
    "rf_read_bytes",
    "rf_write_bytes",
    "weight_buffer_read_bytes",
    "weight_buffer_write_bytes",
)


def _accumulator_snapshot(accumulator: _RunAccumulator) -> dict[str, Any]:
    return {
        "scalars": {
            name: getattr(accumulator, name) for name in _ACCUMULATOR_SCALARS
        },
        "vector_ops_by_opcode": dict(accumulator.vector_ops_by_opcode),
        "memory_bytes_by_space": {
            space: dict(sides)
            for space, sides in accumulator.memory_bytes_by_space.items()
        },
        "per_core_pe_busy_ps": list(accumulator.per_core_pe_busy_ps),
        "per_core_vector_busy_ps": list(accumulator.per_core_vector_busy_ps),
    }


def _scaled_value(end: int, start: int, repetitions: int, label: str) -> int:
    delta = end - start
    if delta < 0:
        raise RuntimeError(f"{label}: cycle accumulator decreased by {delta}")
    return end + delta * repetitions


def _fast_forward_accumulator(
    accumulator: _RunAccumulator,
    before: dict[str, Any],
    after: dict[str, Any],
    repetitions: int,
) -> None:
    for name in _ACCUMULATOR_SCALARS:
        setattr(
            accumulator,
            name,
            _scaled_value(
                after["scalars"][name],
                before["scalars"][name],
                repetitions,
                name,
            ),
        )
    for field_name in ("vector_ops_by_opcode", "memory_bytes_by_space"):
        target = getattr(accumulator, field_name)
        before_mapping = before[field_name]
        after_mapping = after[field_name]
        for key, end_value in after_mapping.items():
            if isinstance(end_value, dict):
                bucket = target.setdefault(key, {})
                for side, nested_end in end_value.items():
                    nested_start = before_mapping.get(key, {}).get(side, 0)
                    bucket[side] = _scaled_value(
                        nested_end,
                        nested_start,
                        repetitions,
                        f"{field_name}.{key}.{side}",
                    )
            else:
                start_value = before_mapping.get(key, 0)
                target[key] = _scaled_value(
                    end_value,
                    start_value,
                    repetitions,
                    f"{field_name}.{key}",
                )
    for field_name in ("per_core_pe_busy_ps", "per_core_vector_busy_ps"):
        start_values = before[field_name]
        end_values = after[field_name]
        if len(start_values) != len(end_values):
            raise RuntimeError(f"{field_name}: core count changed across a cycle")
        setattr(
            accumulator,
            field_name,
            [
                _scaled_value(end, start, repetitions, f"{field_name}[{index}]")
                for index, (start, end) in enumerate(
                    zip(start_values, end_values)
                )
            ],
        )


def _fast_forward_counter_map(
    target: dict[str, int],
    before: dict[str, int],
    after: dict[str, int],
    repetitions: int,
) -> None:
    for key, end_value in after.items():
        target[key] = _scaled_value(
            end_value,
            before.get(key, 0),
            repetitions,
            key,
        )


class DiTDispatcher:
    """Common event-driven dispatch machinery for DiT blocks."""

    def __init__(
        self,
        block_workloads: tuple[WorkloadIR, ...],
        lowering: LoweringConfig,
        cycle_ps: int,
        memory_router: MemoryRouter,
        *,
        pe_backend_factory: Any | None = None,
        trace_enabled: bool = True,
        resource_graph: Any | None = None,
        scheduler: Any | None = None,
    ) -> None:
        if cycle_ps <= 0:
            raise ValueError("cycle_ps must be positive")
        self.block_workloads = block_workloads
        self.lowering = lowering
        self.cycle_ps = cycle_ps
        self.memory_router = memory_router
        self.trace_enabled = trace_enabled
        self._pe_backend_factory = pe_backend_factory
        self.resource_graph = resource_graph
        self.scheduler = scheduler
        self._trace: list[TraceRecord] = []
        self._trace_sequence = 0
        self._local_sram_sequence = 0
        self._operator_executions: dict[str, int] = {}
        self._operator_timing: dict[str, tuple[int, int]] = {}
        self._explicit_block_executions = 0
        self._cycle_skipped_block_executions = 0

        # Per-dispatcher local SRAM and register file.  They are created once
        # and reused across blocks so that wakeup tokens never collide.
        self._local_sram = BankedSRAM(
            name="local_sram",
            capacity_bytes=lowering.local_sram_capacity_bytes,
            num_banks=lowering.local_sram_banks,
            latency_ps=lowering.local_sram_latency_ps,
            bank_queue_depth=16,
            interleave_bytes=lowering.local_sram_interleave_bytes,
        )
        self._rf = RegisterFile(
            name="register_file",
            num_registers=lowering.rf_num_registers,
            register_bits=lowering.rf_register_bits,
            num_read_ports=lowering.rf_read_ports,
            num_write_ports=lowering.rf_write_ports,
            cycle_ps=cycle_ps,
        )
        # Aggregate timing resource for all configured cluster weight buffers.
        # Its capacity and bank count are the physical totals across clusters.
        # Only static HB-WMEM weights use it; zero capacity disables the path.
        self._weight_buffer: BankedSRAM | None = None
        if lowering.cluster_weight_buffer_capacity_bytes > 0:
            self._weight_buffer = BankedSRAM(
                name="cluster_weight_buffer",
                capacity_bytes=lowering.cluster_weight_buffer_capacity_bytes,
                num_banks=lowering.cluster_weight_buffer_banks,
                latency_ps=lowering.local_sram_latency_ps,
                bank_queue_depth=16,
                interleave_bytes=lowering.cluster_weight_buffer_interleave_bytes,
            )

        # Auto-construct a 1-core ResourceGraph when none is provided so that
        # every dispatch path goes through the unified 9-phase staging.
        # Single-core is the ``n_cores == 1`` special case of multicore.
        if resource_graph is None:
            from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
            dtype = "int8" if lowering.element_bytes == 1 else "bf16"
            rg_config = ResourceGraphConfig(
                num_cores=1,
                pe_rows=lowering.tile_m,
                pe_cols=lowering.tile_n,
                cycle_ps=cycle_ps,
                dtype=dtype,
                sram_capacity_bytes=8 * 1024 * 1024,
                sram_num_banks=16,
                sram_latency_ps=max(1, lowering.local_sram_latency_ps),
                sram_bank_queue_depth=1024,
                # Use a large burst so that the DMA does not split workload
                # transfers into thousands of 1 KiB sub-requests at the
                # single-core scale; timing is dominated by the NoC/SRAM
                # backends, not per-burst overhead.
                dma_burst_bytes=4 * 1024 * 1024,
                dma_max_outstanding=256,
                dma_queue_depth=512,
                noc_credits=512,
            )
            resource_graph = ResourceGraph(rg_config)
            scheduler = RoundRobinScheduler(1)
        self.resource_graph = resource_graph
        self.scheduler = scheduler

    @property
    def weight_buffer(self) -> BankedSRAM | None:
        """The aggregate cluster weight-buffer timing resource (3D profiles)."""

        return self._weight_buffer

    def _append_trace(self, kernel: EventKernel, offset_ps: int) -> None:
        if kernel.trace is None:
            return
        for record in kernel.trace.records:
            self._trace.append(
                TraceRecord(
                    self._trace_sequence,
                    offset_ps + record.time_ps,
                    record.target,
                    record.kind,
                    record.payload,
                )
            )
            self._trace_sequence += 1

    @staticmethod
    def _waves(block: Any) -> tuple[tuple[Any, ...], ...]:
        pending = {operator.op_id: operator for operator in block.operators}
        completed: set[str] = set()
        waves: list[tuple[Any, ...]] = []
        while pending:
            ready = tuple(
                operator
                for operator in block.operators
                if operator.op_id in pending and set(operator.dependencies) <= completed
            )
            if not ready:
                raise RuntimeError(f"lowered block dependency deadlock: {sorted(pending)}")
            waves.append(ready)
            for operator in ready:
                pending.pop(operator.op_id)
                completed.add(operator.op_id)
        return tuple(waves)

    def _simulate_block(
        self,
        block_index: int,
        step: int,
        branch: int,
        accumulator: _RunAccumulator,
        id_prefix: str = "",
        *,
        kernel: EventKernel | None = None,
    ) -> None:
        self._simulate_block_multicore(
            block_index, step, branch, accumulator, id_prefix, kernel=kernel
        )


    def _issue_weight_buffer_transfer(
        self,
        operator: Any,
        transfer: Any,
        address: int,
        is_write: bool,
        kernel: EventKernel,
    ) -> list[str]:
        """Issue a cluster-weight-buffer transfer as one request.

        Cross-bank aggregation lives inside ``BankedSRAM`` (identical
        bank-serialization timing, one event per touched bank).
        Returns a list of completion tokens; the caller waits for all of them.
        """
        wb = self._weight_buffer
        assert wb is not None
        token = f"{operator.op_id}.wbuf:{address}:{self._local_sram_sequence}.{'w' if is_write else 'r'}"
        request = MemoryRequest(
            f"{operator.op_id}.wbuf:{address}:{self._local_sram_sequence}",
            address,
            transfer.size_bytes,
            is_write=is_write,
            completion_token=token,
            memory_space=MemorySpace.HB_WMEM,
        )
        self._local_sram_sequence += 1
        self._try_accept_with_retry(wb, request, kernel)
        return [token]

    def _try_accept_with_retry(self, resource: Any, request: Any, kernel: EventKernel) -> Accepted:
        """Issue *request* to *resource*, draining the kernel on backpressure."""

        from tvsim_core.engine.event import Retry

        result = resource.try_accept(request, kernel.now_ps, kernel)
        attempts = 0
        while not isinstance(result, Accepted):
            if not isinstance(result, Retry):
                raise RuntimeError(f"unexpected non-Accepted result: {result}")
            kernel.run(require_tokens=(result.wakeup_token,))
            result = resource.try_accept(request, kernel.now_ps, kernel)
            attempts += 1
            if attempts > 10000:
                raise RuntimeError("excessive retry attempts in _try_accept_with_retry")
        return result

    def _simulate_block_tile_events(
        self,
        lowered: Any,
        step: int,
        branch: int,
        accumulator: _RunAccumulator,
        prefix: str,
        kernel: EventKernel,
        owns_kernel: bool,
        marker: _TraceMarker,
    ) -> None:
        """Execute uncompressed tasks with timed memory events at every level."""

        assert self.resource_graph is not None
        assert self.scheduler is not None
        rg = self.resource_graph
        n_cores = rg.num_cores
        run_start_ps = kernel.now_ps
        accumulator_start_ps = accumulator.now_ps

        pe_busy_before = [core.pe.busy_ps for core in rg.cores]
        vec_busy_before = [core.vector.busy_ps for core in rg.cores]
        ls_r_before = [core.local_sram.read_bytes for core in rg.cores]
        ls_w_before = [core.local_sram.write_bytes for core in rg.cores]
        rf_r_before = [core.rf.read_bytes for core in rg.cores]
        rf_w_before = [core.rf.write_bytes for core in rg.cores]
        global_sram_read_before = rg.global_sram.read_bytes
        global_sram_write_before = rg.global_sram.write_bytes
        memory_busy_before = self.memory_router.busy_ps
        wb_r_before = (
            getattr(self._weight_buffer, "read_bytes", 0)
            if self._weight_buffer is not None
            else 0
        )
        wb_w_before = (
            getattr(self._weight_buffer, "write_bytes", 0)
            if self._weight_buffer is not None
            else 0
        )

        memory_address = 0
        resident_tensor_addresses: dict[str, int] = {}
        operator_windows: list[tuple[str, int, int]] = []
        residency = StreamingResidencyManager(
            name=f"streaming_residency.{self._local_sram_sequence}",
            memory_router=self.memory_router,
            resource_graph=rg,
            weight_buffer=self._weight_buffer,
            # The runner exposes this as the physical transaction granularity.
            # Keep it aligned with the DMA burst so a production run does not
            # silently expand every tile transfer into fixed 64-byte events.
            transaction_bytes=rg.config.system_dma_burst_bytes,
        )
        self._local_sram_sequence += 1
        kernel.register(residency)
        executors: list[TileEventExecutor] = []
        executor_sequence = 0
        for wave in self._waves(lowered):
            operator_issue_ps: dict[str, int] = {}
            transfer_addresses: dict[tuple[str, int], int] = {}
            wave_start_address = memory_address
            for operator in wave:
                source_op_ids = operator.metadata.get(
                    "source_op_ids", (operator.op_id,)
                )
                for source_op_id in source_op_ids:
                    base_id = source_op_id.split(prefix, 1)[-1]
                    self._operator_executions[base_id] = (
                        self._operator_executions.get(base_id, 0) + 1
                    )
                operator_issue_ps[operator.op_id] = kernel.now_ps
                kernel.schedule(
                    kernel.now_ps,
                    marker.name,
                    "operator_issue",
                    {"op_id": operator.op_id, "kind": operator.kind},
                    EventPriority.ISSUE,
                )
                for transfer_index, transfer in enumerate(operator.memory_transfers):
                    transfer_addresses[(operator.op_id, transfer_index)] = memory_address
                    memory_address += transfer.size_bytes

            # Launch bounded asynchronous task pipelines for every ready operator.
            task_completion_tokens: list[str] = []
            virtual_address = memory_address
            for operator in wave:
                assignment = self.scheduler.assign(operator)
                schedule = operator.task_memory_schedule
                if schedule is None:
                    raise RuntimeError(f"{operator.op_id}: no tile-event memory schedule")
                bindings: dict[str, BufferBinding] = {}
                for buffer in schedule.buffers:
                    semantic_transfer = None
                    if buffer.semantic_transfer_index is None:
                        if (
                            buffer.tensor_id is not None
                            and buffer.tensor_id in resident_tensor_addresses
                        ):
                            base = resident_tensor_addresses[buffer.tensor_id]
                        elif buffer.kind == BufferKind.ACTIVATION:
                            raise RuntimeError(
                                f"{operator.op_id}: virtual input tensor "
                                f"{buffer.tensor_id!r} has no resident producer"
                            )
                        else:
                            base = virtual_address
                            virtual_address += buffer.size_bytes
                    else:
                        try:
                            semantic_transfer = operator.memory_transfers[
                                buffer.semantic_transfer_index
                            ]
                            base = transfer_addresses[
                                (operator.op_id, buffer.semantic_transfer_index)
                            ]
                        except KeyError as error:
                            raise RuntimeError(
                                f"{operator.op_id}: invalid semantic transfer binding for "
                                f"{buffer.buffer_id}"
                            ) from error
                        base += buffer.semantic_offset_bytes
                    backing_space = (
                        semantic_transfer.memory_space
                        if buffer.semantic_transfer_index is not None
                        and not semantic_transfer.is_write
                        else None
                    )
                    offchip_write_space = (
                        semantic_transfer.memory_space
                        if semantic_transfer is not None and semantic_transfer.is_write
                        else None
                    )
                    bindings[buffer.buffer_id] = BufferBinding(
                        buffer,
                        base,
                        backing_memory_space=backing_space,
                        offchip_write_space=offchip_write_space,
                    )
                    if buffer.tensor_id is not None and buffer.kind == BufferKind.OUTPUT:
                        resident_tensor_addresses[buffer.tensor_id] = base
                executor = TileEventExecutor(
                    name=f"tile_event_executor.{executor_sequence}.{operator.op_id}",
                    operator=operator,
                    assignments=assignment,
                    bindings=bindings,
                    resource_graph=rg,
                    memory_router=self.memory_router,
                    residency=residency,
                    weight_buffer=self._weight_buffer,
                    direct_weight_to_local_sram=self.lowering.hb_wmem_direct_to_local_sram,
                    buffer_slots_per_core=self.lowering.tile_buffer_slots,
                    marker=marker,
                )
                executor_sequence += 1
                executors.append(executor)
                kernel.register(executor)
                executor.start(kernel)
                task_completion_tokens.extend(executor.completion_tokens)
            if task_completion_tokens:
                kernel.run(require_tokens=tuple(task_completion_tokens))
                for token in task_completion_tokens:
                    kernel.retire_token(token)

            for operator in wave:
                accumulator.memory_bytes += operator.memory_bytes
                if operator.kind in {"gemm", "attention"}:
                    accumulator.gemm_memory_bytes += operator.memory_bytes
                else:
                    accumulator.vector_memory_bytes += operator.memory_bytes
                accumulator.gemm_macs += operator.macs
                accumulator.vector_elements += operator.vector_elements
                for opcode, elements in operator.vector_opcode_counts.items():
                    accumulator.vector_ops_by_opcode[opcode] = (
                        accumulator.vector_ops_by_opcode.get(opcode, 0) + elements
                    )
                operator_windows.append(
                    (operator.op_id, operator_issue_ps[operator.op_id], kernel.now_ps)
                )
            memory_address = max(memory_address, virtual_address, wave_start_address)

        timing_offset = accumulator_start_ps if owns_kernel else 0
        for op_id, start_ps, end_ps in operator_windows:
            self._operator_timing[op_id] = (
                timing_offset + start_ps,
                timing_offset + end_ps,
            )

        self._append_trace(kernel, accumulator_start_ps if owns_kernel else 0)
        if owns_kernel:
            accumulator.now_ps += kernel.now_ps - run_start_ps
        else:
            accumulator.now_ps = kernel.now_ps
        if not accumulator.per_core_pe_busy_ps:
            accumulator.per_core_pe_busy_ps = [0] * n_cores
            accumulator.per_core_vector_busy_ps = [0] * n_cores
        for core_index, core in enumerate(rg.cores):
            pe_busy = core.pe.busy_ps - pe_busy_before[core_index]
            vector_now = core.vector.busy_ps
            vector_busy = vector_now - vec_busy_before[core_index]
            accumulator.per_core_pe_busy_ps[core_index] += pe_busy
            accumulator.per_core_vector_busy_ps[core_index] += vector_busy
            accumulator.pe_busy_ps += pe_busy
            accumulator.vector_busy_ps += vector_busy
            # In tile-event mode these counters come only from explicit timed
            # SRAM/RF requests.  PE/vector analytical action counters would be
            # duplicates of the same accesses.
            accumulator.local_sram_read_bytes += (
                core.local_sram.read_bytes - ls_r_before[core_index]
            )
            accumulator.local_sram_write_bytes += (
                core.local_sram.write_bytes - ls_w_before[core_index]
            )
            accumulator.rf_read_bytes += core.rf.read_bytes - rf_r_before[core_index]
            accumulator.rf_write_bytes += core.rf.write_bytes - rf_w_before[core_index]
        global_read = rg.global_sram.read_bytes - global_sram_read_before
        global_write = rg.global_sram.write_bytes - global_sram_write_before
        accumulator.sram_memory_bytes += global_read + global_write
        accumulator.add_space_bytes(MemorySpace.GLOBAL_SRAM, global_read, False)
        accumulator.add_space_bytes(MemorySpace.GLOBAL_SRAM, global_write, True)
        accumulator.memory_busy_ps += self.memory_router.busy_ps - memory_busy_before
        for space, size in residency.offchip_read_bytes.items():
            accumulator.add_space_bytes(space, size, False)
        for executor in executors:
            for space, size in executor.offchip_read_bytes.items():
                accumulator.add_space_bytes(space, size, False)
            for space, size in executor.offchip_write_bytes.items():
                accumulator.add_space_bytes(space, size, True)
        if self._weight_buffer is not None:
            accumulator.weight_buffer_read_bytes += (
                self._weight_buffer.read_bytes - wb_r_before
            )
            accumulator.weight_buffer_write_bytes += (
                self._weight_buffer.write_bytes - wb_w_before
            )

    def _simulate_block_multicore(
        self,
        block_index: int,
        step: int,
        branch: int,
        accumulator: _RunAccumulator,
        id_prefix: str = "",
        *,
        kernel: EventKernel | None = None,
    ) -> None:
        """Unified multi-core dispatch with full 9-phase memory staging.

        Single-core is the ``n_cores == 1`` special case of this path; there
        is no separate single-core code path. Each wave follows the named data
        path: off-chip read, global-SRAM staging, local-SRAM staging, register
        file load, compute, register-file drain, local-SRAM drain, global-SRAM
        drain, and off-chip write.

        Static HB-WMEM weights use the cluster weight buffer when present
        (weight-buffer write followed by local-SRAM staging); under
        ``hb_wmem_direct_to_local_sram`` they land in local SRAM directly.
        """
        assert self.resource_graph is not None
        assert self.scheduler is not None
        rg = self.resource_graph
        n_cores = rg.num_cores
        prefix = f"s{step}.b{branch}."
        if id_prefix:
            prefix = f"{id_prefix}{prefix}"
        lowered = lower_dit_block(
            self.block_workloads[block_index], self.lowering, id_prefix=prefix
        )
        owns_kernel = kernel is None
        if owns_kernel:
            kernel = EventKernel(trace_enabled=self.trace_enabled)
            self.memory_router.register_backends(kernel)
            rg.register(kernel)
            if self._weight_buffer is not None:
                kernel.register(self._weight_buffer)
        self.scheduler.reset()
        marker = _TraceMarker()
        kernel.register(marker)

        if self.lowering.memory_timing_mode == "tile_events":
            self._simulate_block_tile_events(
                lowered,
                step,
                branch,
                accumulator,
                prefix,
                kernel,
                owns_kernel,
                marker,
            )
            return

        pe_busy_before = [core.pe.busy_ps for core in rg.cores]
        vec_busy_before = [core.vector.busy_ps for core in rg.cores]
        ls_r_before = [core.local_sram.read_bytes for core in rg.cores]
        ls_w_before = [core.local_sram.write_bytes for core in rg.cores]
        rf_r_before = [core.rf.read_bytes for core in rg.cores]
        rf_w_before = [core.rf.write_bytes for core in rg.cores]
        pe_ls_r_before = [getattr(core.pe, "local_sram_read_bytes", 0) for core in rg.cores]
        pe_ls_w_before = [getattr(core.pe, "local_sram_write_bytes", 0) for core in rg.cores]
        pe_rf_r_before = [getattr(core.pe, "rf_read_bytes", 0) for core in rg.cores]
        pe_rf_w_before = [getattr(core.pe, "rf_write_bytes", 0) for core in rg.cores]
        vec_ls_r_before = [core.vector.local_sram_read_bytes for core in rg.cores]
        vec_ls_w_before = [core.vector.local_sram_write_bytes for core in rg.cores]
        vec_rf_r_before = [core.vector.rf_read_bytes for core in rg.cores]
        vec_rf_w_before = [core.vector.rf_write_bytes for core in rg.cores]
        wb_r_before = getattr(self._weight_buffer, "read_bytes", 0) if self._weight_buffer is not None else 0
        wb_w_before = getattr(self._weight_buffer, "write_bytes", 0) if self._weight_buffer is not None else 0
        global_sram_read_before = rg.global_sram.read_bytes
        global_sram_write_before = rg.global_sram.write_bytes
        memory_busy_before = self.memory_router.busy_ps

        use_wbuf = self._weight_buffer is not None
        direct = self.lowering.hb_wmem_direct_to_local_sram
        stage_through_sram = self.lowering.stage_through_sram

        def _is_weight(t: Any) -> bool:
            return (
                t.traffic_class == TrafficClass.STATIC_WEIGHT
                and t.memory_space == MemorySpace.HB_WMEM
            )

        def _split_chunks(
            size_bytes: int, core_ids: tuple[int, ...]
        ) -> list[tuple[int, int, int]]:
            """Split bytes only across cores assigned work for the operator."""
            if size_bytes <= 0:
                return []
            chunk, remainder = divmod(size_bytes, len(core_ids))
            out: list[tuple[int, int, int]] = []
            off = 0
            for position, core_index in enumerate(core_ids):
                sz = chunk + (1 if position < remainder else 0)
                if sz <= 0:
                    continue
                out.append((core_index, off, sz))
                off += sz
            if off != size_bytes:
                raise RuntimeError(
                    f"multicore byte split lost data: split={off}, expected={size_bytes}"
                )
            return out

        memory_address = 0
        operator_windows: list[tuple[str, int, int]] = []

        for wave in self._waves(lowered):
            operator_issue_ps: dict[str, int] = {}
            assignments_by_operator = {
                operator.op_id: self.scheduler.assign(operator) for operator in wave
            }
            active_cores_by_operator = {
                operator.op_id: tuple(
                    sorted(set(assignments_by_operator[operator.op_id].values()))
                )
                for operator in wave
            }
            for operator in wave:
                base_id = operator.op_id.split(prefix, 1)[-1]
                self._operator_executions[base_id] = (
                    self._operator_executions.get(base_id, 0) + 1
                )
                operator_issue_ps[operator.op_id] = kernel.now_ps
                kernel.schedule(
                    kernel.now_ps, marker.name, "operator_issue",
                    {"op_id": operator.op_id, "kind": operator.kind},
                    EventPriority.ISSUE,
                )

            read_xfers = [t for op in wave for t in op.memory_transfers if not t.is_write]
            write_xfers = [t for op in wave for t in op.memory_transfers if t.is_write]

            # ---- Off-chip DRAM read (memory_router) ----
            offchip_read_tokens: list[str] = []
            addr = memory_address
            for operator in wave:
                for transfer in operator.memory_transfers:
                    if transfer.is_write:
                        continue
                    for _ci, off, sz in _split_chunks(
                        transfer.size_bytes, active_cores_by_operator[operator.op_id]
                    ):
                        token = (
                            f"{operator.op_id}.offchip_read.{transfer.memory_space.value}:"
                            f"{addr + off}:{sz}.done"
                        )
                        req = MemoryRequest(
                            f"{operator.op_id}.offchip_read.{addr + off}",
                            addr + off, sz, is_write=False,
                            completion_token=token,
                            memory_space=transfer.memory_space,
                        )
                        self._try_accept_with_retry(self.memory_router, req, kernel)
                        offchip_read_tokens.append(token)
                        accumulator.add_space_bytes(transfer.memory_space, sz, False)
                    addr += transfer.size_bytes
            if offchip_read_tokens:
                kernel.run(require_tokens=tuple(offchip_read_tokens))

            # ---- DMA → NoC → GlobalSRAM write (per-core landing) ----
            global_sram_stage_tokens: list[str] = []
            addr = memory_address
            for operator in (wave if stage_through_sram else ()):
                for transfer in operator.memory_transfers:
                    if transfer.is_write:
                        continue
                    if _is_weight(transfer) and direct:
                        addr += transfer.size_bytes
                        continue
                    if _is_weight(transfer) and use_wbuf:
                        wb_addr = addr % self._weight_buffer.capacity_bytes
                        tokens = self._issue_weight_buffer_transfer(
                            operator, transfer, wb_addr, is_write=True, kernel=kernel,
                        )
                        global_sram_stage_tokens.extend(tokens)
                        addr += transfer.size_bytes
                        continue
                    for ci, off, sz in _split_chunks(
                        transfer.size_bytes, active_cores_by_operator[operator.op_id]
                    ):
                        token = f"{operator.op_id}.global_sram_stage.gs:{addr + off}:{ci}.w"
                        req = MemoryRequest(
                            f"{operator.op_id}.global_sram_stage.gs:{addr + off}:{ci}",
                            addr + off, sz, is_write=True,
                            completion_token=token,
                            memory_space=MemorySpace.GLOBAL_SRAM,
                        )
                        self._try_accept_with_retry(rg.system_dma_channels[ci], req, kernel)
                        global_sram_stage_tokens.append(token)
                    addr += transfer.size_bytes
            if global_sram_stage_tokens:
                kernel.run(require_tokens=tuple(global_sram_stage_tokens))

            # ---- GlobalSRAM → per-core LocalSRAM write ----
            local_sram_stage_tokens: list[str] = []
            addr = 0
            for operator in (wave if stage_through_sram else ()):
                for transfer in operator.memory_transfers:
                    if transfer.is_write:
                        continue
                    if _is_weight(transfer) and use_wbuf and not direct:
                        wb_addr = addr % self._weight_buffer.capacity_bytes
                        wb_tokens = self._issue_weight_buffer_transfer(
                            operator, transfer, wb_addr, is_write=False, kernel=kernel,
                        )
                        local_sram_stage_tokens.extend(wb_tokens)
                    for ci, off, sz in _split_chunks(
                        transfer.size_bytes, active_cores_by_operator[operator.op_id]
                    ):
                        ls_addr = (addr + off) % rg.cores[ci].local_sram.capacity_bytes
                        token = f"{operator.op_id}.local_sram_stage.ls{ci}:{addr + off}.w"
                        req = MemoryRequest(
                            f"{operator.op_id}.local_sram_stage.ls{ci}:{addr + off}",
                            ls_addr, sz, is_write=True,
                            completion_token=token,
                            memory_space=MemorySpace.GLOBAL_SRAM,
                        )
                        self._try_accept_with_retry(rg.cores[ci].local_dma, req, kernel)
                        local_sram_stage_tokens.append(token)
                    addr += transfer.size_bytes
            if local_sram_stage_tokens:
                kernel.run(require_tokens=tuple(local_sram_stage_tokens))

            # ---- LocalSRAM → per-core RF write ----
            register_file_load_tokens: list[str] = []
            addr = memory_address
            for operator in (wave if stage_through_sram else ()):
                for transfer in operator.memory_transfers:
                    if transfer.is_write:
                        continue
                    for ci, off, sz in _split_chunks(
                        transfer.size_bytes, active_cores_by_operator[operator.op_id]
                    ):
                        token = f"{operator.op_id}.register_file_load.rf{ci}:{addr + off}.w"
                        req = MemoryRequest(
                            f"{operator.op_id}.register_file_load.rf{ci}:{addr + off}",
                            addr + off, sz, is_write=True,
                            completion_token=token,
                            memory_space=MemorySpace.GLOBAL_SRAM,
                        )
                        self._try_accept_with_retry(rg.cores[ci].rf, req, kernel)
                        register_file_load_tokens.append(token)
                    addr += transfer.size_bytes
            if register_file_load_tokens:
                kernel.run(require_tokens=tuple(register_file_load_tokens))

            # ---- RF → PE/vector compute (scheduler assigns tiles) ----
            compute_tokens: list[str] = []
            for operator in wave:
                assignment = assignments_by_operator[operator.op_id]
                if operator.kind == "gemm":
                    tid_attr, kind = "tile_id", "tile_issue"
                else:
                    tid_attr, kind = "instruction_id", "vector_issue"
                core_buckets: dict[int, list[Any]] = {}
                for task in operator.tasks:
                    tid = getattr(task, tid_attr)
                    cid = assignment[tid]
                    core_buckets.setdefault(cid, []).append(task)
                core_ids = sorted(core_buckets.keys())
                max_bucket = max((len(b) for b in core_buckets.values()), default=0)
                for slot in range(max_bucket):
                    for cid in core_ids:
                        bucket = core_buckets[cid]
                        if slot < len(bucket):
                            task = bucket[slot]
                            tid = getattr(task, tid_attr)
                            payload = {"parent_op": operator.op_id}
                            if operator.kind == "gemm":
                                payload["tile_id"] = tid
                                result = self._try_accept_with_retry(rg.cores[cid].pe, task, kernel)
                            else:
                                payload["instruction_id"] = tid
                                result = self._try_accept_with_retry(rg.cores[cid].vector, task, kernel)
                            compute_tokens.append(result.completion_token)
                            kernel.schedule(
                                kernel.now_ps, marker.name, kind, payload, EventPriority.ISSUE,
                            )
            for core in rg.cores:
                getattr(core.pe, "flush", lambda k: None)(kernel)
                getattr(core.vector, "flush", lambda k: None)(kernel)
            if compute_tokens:
                kernel.run(require_tokens=tuple(compute_tokens))

            # ---- RF read (per-core, results out) ----
            register_file_drain_tokens: list[str] = []
            addr = memory_address
            for operator in (wave if stage_through_sram else ()):
                for transfer in operator.memory_transfers:
                    if not transfer.is_write:
                        continue
                    for ci, off, sz in _split_chunks(
                        transfer.size_bytes, active_cores_by_operator[operator.op_id]
                    ):
                        token = f"{operator.op_id}.register_file_drain.rf{ci}:{addr + off}.r"
                        req = MemoryRequest(
                            f"{operator.op_id}.register_file_drain.rf{ci}:{addr + off}",
                            addr + off, sz, is_write=False,
                            completion_token=token,
                            memory_space=MemorySpace.GLOBAL_SRAM,
                        )
                        self._try_accept_with_retry(rg.cores[ci].rf, req, kernel)
                        register_file_drain_tokens.append(token)
                    addr += transfer.size_bytes
            if register_file_drain_tokens:
                kernel.run(require_tokens=tuple(register_file_drain_tokens))

            # ---- LocalSRAM read (per-core, results out) ----
            local_sram_drain_tokens: list[str] = []
            addr = 0
            for operator in (wave if stage_through_sram else ()):
                for transfer in operator.memory_transfers:
                    if not transfer.is_write:
                        continue
                    for ci, off, sz in _split_chunks(
                        transfer.size_bytes, active_cores_by_operator[operator.op_id]
                    ):
                        ls_addr = (addr + off) % rg.cores[ci].local_sram.capacity_bytes
                        token = f"{operator.op_id}.local_sram_drain.ls{ci}:{addr + off}.r"
                        req = MemoryRequest(
                            f"{operator.op_id}.local_sram_drain.ls{ci}:{addr + off}",
                            ls_addr, sz, is_write=False,
                            completion_token=token,
                            memory_space=MemorySpace.GLOBAL_SRAM,
                        )
                        self._try_accept_with_retry(rg.cores[ci].local_sram, req, kernel)
                        local_sram_drain_tokens.append(token)
                    addr += transfer.size_bytes
            if local_sram_drain_tokens:
                kernel.run(require_tokens=tuple(local_sram_drain_tokens))

            # ---- GlobalSRAM read (shared, results out) ----
            global_sram_drain_tokens: list[str] = []
            addr = memory_address
            for operator in (wave if stage_through_sram else ()):
                for transfer in operator.memory_transfers:
                    if not transfer.is_write:
                        continue
                    for _ci, off, sz in _split_chunks(
                        transfer.size_bytes, active_cores_by_operator[operator.op_id]
                    ):
                        token = f"{operator.op_id}.global_sram_drain.gs:{addr + off}.r"
                        req = MemoryRequest(
                            f"{operator.op_id}.global_sram_drain.gs:{addr + off}",
                            addr + off, sz, is_write=False,
                            completion_token=token,
                            memory_space=MemorySpace.GLOBAL_SRAM,
                        )
                        self._try_accept_with_retry(rg.global_sram, req, kernel)
                        global_sram_drain_tokens.append(token)
                    addr += transfer.size_bytes
            if global_sram_drain_tokens:
                kernel.run(require_tokens=tuple(global_sram_drain_tokens))

            # ---- Off-chip DRAM write (memory_router) ----
            offchip_write_tokens: list[str] = []
            addr = memory_address
            for operator in wave:
                for transfer in operator.memory_transfers:
                    if not transfer.is_write:
                        continue
                    for _ci, off, sz in _split_chunks(
                        transfer.size_bytes, active_cores_by_operator[operator.op_id]
                    ):
                        token = (
                            f"{operator.op_id}.offchip_write.{transfer.memory_space.value}:"
                            f"{addr + off}:{sz}.done"
                        )
                        req = MemoryRequest(
                            f"{operator.op_id}.offchip_write.{addr + off}",
                            addr + off, sz, is_write=True,
                            completion_token=token,
                            memory_space=transfer.memory_space,
                        )
                        self._try_accept_with_retry(self.memory_router, req, kernel)
                        offchip_write_tokens.append(token)
                        accumulator.add_space_bytes(transfer.memory_space, sz, True)
                    addr += transfer.size_bytes
            if offchip_write_tokens:
                kernel.run(require_tokens=tuple(offchip_write_tokens))

            # Record operator windows and aggregate bytes/MACs.
            for operator in wave:
                accumulator.memory_bytes += operator.memory_bytes
                if operator.kind == "gemm":
                    accumulator.gemm_memory_bytes += operator.memory_bytes
                else:
                    accumulator.vector_memory_bytes += operator.memory_bytes
                accumulator.gemm_macs += operator.macs
                accumulator.vector_elements += operator.vector_elements
                counts = getattr(operator, "vector_opcode_counts", {})
                if counts:
                    for opcode, elems in counts.items():
                        accumulator.vector_ops_by_opcode[opcode] = (
                            accumulator.vector_ops_by_opcode.get(opcode, 0) + elems
                        )
                elif operator.kind != "gemm":
                    for task in operator.tasks:
                        opcode = getattr(task, "opcode", None)
                        if opcode is None:
                            continue
                        elements = getattr(task, "elements", 0)
                        accumulator.vector_ops_by_opcode[opcode] = (
                            accumulator.vector_ops_by_opcode.get(opcode, 0) + elements
                        )
                start_ps = operator_issue_ps[operator.op_id]
                operator_windows.append((operator.op_id, start_ps, kernel.now_ps))
            memory_address += sum(
                transfer.size_bytes
                for operator in wave
                for transfer in operator.memory_transfers
            )

        offset_ps = accumulator.now_ps
        for op_id, start_ps, end_ps in operator_windows:
            self._operator_timing[op_id] = (offset_ps + start_ps, offset_ps + end_ps)

        self._append_trace(kernel, accumulator.now_ps)
        if owns_kernel:
            accumulator.now_ps += kernel.now_ps
        else:
            accumulator.now_ps = kernel.now_ps
        if not accumulator.per_core_pe_busy_ps:
            accumulator.per_core_pe_busy_ps = [0] * n_cores
            accumulator.per_core_vector_busy_ps = [0] * n_cores
        for i, core in enumerate(rg.cores):
            pe_busy_delta = core.pe.busy_ps - pe_busy_before[i]
            vec_now = core.vector.busy_ps
            vector_busy_delta = vec_now - vec_busy_before[i]
            accumulator.per_core_pe_busy_ps[i] += pe_busy_delta
            accumulator.per_core_vector_busy_ps[i] += vector_busy_delta
            accumulator.pe_busy_ps += pe_busy_delta
            accumulator.vector_busy_ps += vector_busy_delta
            accumulator.local_sram_read_bytes += (
                core.local_sram.read_bytes
                - ls_r_before[i]
                + getattr(core.pe, "local_sram_read_bytes", 0)
                - pe_ls_r_before[i]
                + core.vector.local_sram_read_bytes
                - vec_ls_r_before[i]
            )
            accumulator.local_sram_write_bytes += (
                core.local_sram.write_bytes
                - ls_w_before[i]
                + getattr(core.pe, "local_sram_write_bytes", 0)
                - pe_ls_w_before[i]
                + core.vector.local_sram_write_bytes
                - vec_ls_w_before[i]
            )
            accumulator.rf_read_bytes += (
                core.rf.read_bytes
                - rf_r_before[i]
                + getattr(core.pe, "rf_read_bytes", 0)
                - pe_rf_r_before[i]
                + core.vector.rf_read_bytes
                - vec_rf_r_before[i]
            )
            accumulator.rf_write_bytes += (
                core.rf.write_bytes
                - rf_w_before[i]
                + getattr(core.pe, "rf_write_bytes", 0)
                - pe_rf_w_before[i]
                + core.vector.rf_write_bytes
                - vec_rf_w_before[i]
            )
        global_sram_read = rg.global_sram.read_bytes - global_sram_read_before
        global_sram_write = rg.global_sram.write_bytes - global_sram_write_before
        accumulator.sram_memory_bytes += global_sram_read + global_sram_write
        accumulator.add_space_bytes(MemorySpace.GLOBAL_SRAM, global_sram_read, False)
        accumulator.add_space_bytes(MemorySpace.GLOBAL_SRAM, global_sram_write, True)
        accumulator.memory_busy_ps += self.memory_router.busy_ps - memory_busy_before
        if self._weight_buffer is not None:
            accumulator.weight_buffer_read_bytes += getattr(self._weight_buffer, "read_bytes", 0) - wb_r_before
            accumulator.weight_buffer_write_bytes += getattr(self._weight_buffer, "write_bytes", 0) - wb_w_before

    def _simulate_cache_traffic(
        self,
        execution: CacheExecution,
        runtime: CacheDiTRuntime,
        action: str,
        accumulator: _RunAccumulator,
        *,
        kernel: EventKernel | None = None,
        id_suffix: str = "",
    ) -> None:
        busy_before = self.memory_router.busy_ps
        traffic = next(item for item in runtime.memory_traffic(execution) if item.action == action)
        owns_kernel = kernel is None
        if owns_kernel:
            kernel = EventKernel(trace_enabled=self.trace_enabled)
            marker = _TraceMarker()
            self.memory_router.register_backends(kernel)
            kernel.register(marker)
            schedule_target = marker.name
            schedule_time = 0
        else:
            schedule_target = "dispatcher"
            schedule_time = kernel.now_ps
        token = f"cache.s{execution.step}.b{execution.branch}.{action}{id_suffix}.done"
        memory_space = MemorySpace(traffic.memory_space)
        request = MemoryRequest(
            token,
            traffic.address,
            traffic.size_bytes,
            is_write=traffic.is_write,
            completion_token=token,
            memory_space=memory_space,
        )
        result = self.memory_router.try_accept(request, schedule_time, kernel)
        if not isinstance(result, Accepted):
            raise RuntimeError(f"cache memory rejected {action}")
        kernel.schedule(
            schedule_time,
            schedule_target,
            "cache_memory_issue",
            {
                "action": action,
                "tensor": traffic.tensor,
                "size_bytes": traffic.size_bytes,
                "is_write": traffic.is_write,
                "memory_space": memory_space.value,
            },
            EventPriority.ISSUE,
        )
        kernel.run(require_tokens=(token,))
        self._append_trace(kernel, accumulator.now_ps)
        if owns_kernel:
            accumulator.now_ps += kernel.now_ps
        else:
            accumulator.now_ps = kernel.now_ps
        accumulator.memory_bytes += traffic.size_bytes
        accumulator.cache_memory_bytes += traffic.size_bytes
        accumulator.add_space_bytes(memory_space, traffic.size_bytes, traffic.is_write)
        accumulator.memory_busy_ps += self.memory_router.busy_ps - busy_before

    def _build_result(
        self,
        accumulator: _RunAccumulator,
        executed: dict[str, int],
        cache_executions: tuple[CacheExecution, ...],
        naive_stale: tuple[int, int] = (0, 0),
    ) -> DispatchResult:
        busy_ps_by_resource: dict[str, int] = {
            "pe_array": accumulator.pe_busy_ps,
            "vector_pipeline": accumulator.vector_busy_ps,
            "memory": accumulator.memory_busy_ps,
        }
        if self.resource_graph is not None and accumulator.per_core_pe_busy_ps:
            for i, (pe_busy, vec_busy) in enumerate(
                zip(
                    accumulator.per_core_pe_busy_ps,
                    accumulator.per_core_vector_busy_ps,
                )
            ):
                busy_ps_by_resource[f"pe_core{i}"] = pe_busy
                busy_ps_by_resource[f"vector_core{i}"] = vec_busy
        return DispatchResult(
            accumulator.now_ps,
            busy_ps_by_resource,
            accumulator.memory_bytes,
            accumulator.gemm_memory_bytes,
            accumulator.vector_memory_bytes,
            accumulator.cache_memory_bytes,
            accumulator.sram_memory_bytes,
            accumulator.gemm_macs,
            accumulator.vector_elements,
            executed,
            dict(sorted(self._operator_executions.items())),
            cache_executions,
            tuple(self._trace),
            self.block_workloads,
            dict(sorted(self._operator_timing.items())),
            {
                space: dict(sorted(sides.items()))
                for space, sides in sorted(accumulator.memory_bytes_by_space.items())
            },
            accumulator.local_sram_read_bytes,
            accumulator.local_sram_write_bytes,
            accumulator.rf_read_bytes,
            accumulator.rf_write_bytes,
            accumulator.weight_buffer_read_bytes,
            accumulator.weight_buffer_write_bytes,
            dict(sorted(accumulator.vector_ops_by_opcode.items())),
            self._explicit_block_executions,
            self._cycle_skipped_block_executions,
            naive_stale[0],
            naive_stale[1],
        )


class TinyDiTDispatcher(DiTDispatcher):
    def __init__(
        self,
        config: TinyDiTConfig,
        *,
        lpddr5_backend: str = "fixed",
        hb_wmem_backend: str = "fixed",
        memory_latency_ps: int | None = None,
        max_outstanding: int = 128,
        memory_router: MemoryRouter | None = None,
        lpddr5_simulation: Any | None = None,
        hb_wmem_simulation: Any | None = None,
        hb_wmem_hbm3_proxy: bool = False,
        pe_backend_factory: Any | None = None,
        trace_enabled: bool = True,
        resource_graph: Any | None = None,
        scheduler: Any | None = None,
    ) -> None:
        block_workloads = tuple(
            build_tiny_dit_block(config, block) for block in range(config.blocks)
        )
        lowering = LoweringConfig(
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            tile_k=config.tile_k,
            vector_chunk=config.vector_chunk,
            element_bytes=config.element_bytes,
        )
        if memory_router is None:
            latency = config.memory_latency_ps if memory_latency_ps is None else memory_latency_ps
            memory_router = MemoryRouter(
                create_memory_backends(
                    lpddr5_backend=lpddr5_backend,
                    hb_wmem_backend=hb_wmem_backend,
                    fixed_latency_ps=latency,
                    max_outstanding=max_outstanding,
                    memory_cycle_ps=config.cycle_ps,
                    lpddr5_simulation=lpddr5_simulation,
                    hb_wmem_simulation=hb_wmem_simulation,
                    hb_wmem_hbm3_proxy=hb_wmem_hbm3_proxy,
                )
            )
        super().__init__(
            block_workloads,
            lowering,
            config.cycle_ps,
            memory_router,
            pe_backend_factory=pe_backend_factory,
            trace_enabled=trace_enabled,
            resource_graph=resource_graph,
            scheduler=scheduler,
        )
        self.config = config

    def _cache_refs(self, branch: int) -> dict[str, CacheTensorRef]:
        tensor_bytes = self.config.tokens * self.config.hidden * self.config.element_bytes
        branch_base = 0x100000 + branch * 0x10000
        return {
            name: CacheTensorRef(name, branch_base + index * 0x1000, tensor_bytes, self.config.dtype)
            for index, name in enumerate(("Fn", "Mn", "RMn"))
        }

    def run(self) -> DispatchResult:
        self._trace.clear()
        self._trace_sequence = 0
        self._operator_executions.clear()
        self._operator_timing.clear()
        decisions = {
            (step, branch): ("hit" if state == "H" else "miss")
            for step, state in enumerate(self.config.schedule_pattern)
            if state != "W"
            for branch in range(self.config.cfg_branches)
        }
        runtime = CacheDiTRuntime(
            CacheDiTConfig(
                self.config.warmup_steps,
                self.config.fn_blocks,
                self.config.blocks,
            ),
            ReplayDecisionProvider(decisions),
        )
        accumulator = _RunAccumulator()
        executed = {state: 0 for state in "WHM"}
        cache_executions: list[CacheExecution] = []
        persistent_kernel = EventKernel(trace_enabled=self.trace_enabled)
        persistent_marker = _TraceMarker()
        persistent_kernel.register(persistent_marker)
        self.memory_router.register_backends(persistent_kernel)
        persistent_kernel.register(self._local_sram)
        persistent_kernel.register(self._rf)
        if self._weight_buffer is not None:
            persistent_kernel.register(self._weight_buffer)
        if self.resource_graph is not None:
            self.resource_graph.register(persistent_kernel)
        for step, state in enumerate(self.config.schedule_pattern):
            for branch in range(self.config.cfg_branches):
                refs = self._cache_refs(branch)
                execution = runtime.execute_step(
                    step,
                    branch,
                    judge_score=0.0,
                    new_state=refs if state in {"W", "M"} else None,
                )
                cache_executions.append(execution)
                for action in execution.actions:
                    if action.startswith(("load_", "store_")):
                        self._simulate_cache_traffic(
                            execution, runtime, action, accumulator,
                            kernel=persistent_kernel,
                        )
                    elif action == "run_all_blocks":
                        for block in range(self.config.blocks):
                            self._simulate_block(block, step, branch, accumulator,
                                                  kernel=persistent_kernel)
                            executed[state] += 1
                    elif action == "run_Fn_blocks":
                        for block in range(self.config.fn_blocks):
                            self._simulate_block(block, step, branch, accumulator,
                                                  kernel=persistent_kernel)
                            executed[state] += 1
                    elif action == "run_remaining_blocks":
                        for block in range(self.config.fn_blocks, self.config.blocks):
                            self._simulate_block(block, step, branch, accumulator,
                                                  kernel=persistent_kernel)
                            executed[state] += 1

        return self._build_result(accumulator, executed, tuple(cache_executions))


from tvsim_core.inputs import load_hardware_config

_DEFAULT_HW = load_hardware_config("modeled_asic_3d")


@dataclass(frozen=True)
class WanExecutionConfig:
    """Hardware/execution parameters for a real Wan workload.

    Defaults are read from ``tvsim_core/inputs/hardware_config/modeled_asic_3d.json``
    so that the simulator no longer relies on hard-coded hardware constants.
    """

    tile_m: int = _DEFAULT_HW.array_rows
    tile_n: int = _DEFAULT_HW.array_cols
    tile_k: int = _DEFAULT_HW.array_cols
    vector_chunk: int = 512
    aggregate_folds: bool = True
    coarse_vector: bool = True
    coarse_gemm: bool = True
    memory_timing_mode: str = "operator_envelope"
    tile_buffer_slots: int = 2
    cycle_ps: int = field(default_factory=lambda: int(1e12 / _DEFAULT_HW.clock_hz))
    lpddr5_backend: str = field(default_factory=lambda: _DEFAULT_HW.memory_backend("lpddr5").backend)
    hb_wmem_backend: str = field(default_factory=lambda: _DEFAULT_HW.memory_backend("hb_wmem").backend)
    memory_latency_ps: int = field(default_factory=lambda: _DEFAULT_HW.memory_backend("lpddr5").latency_ps)
    hb_wmem_latency_ps: int = field(default_factory=lambda: _DEFAULT_HW.memory_backend("hb_wmem").latency_ps)
    lpddr5_bandwidth_bytes_per_ps: float = field(
        default_factory=lambda: (_DEFAULT_HW.memory_backend("lpddr5").bandwidth_gbs or 6.4) / 1e3
    )
    hb_wmem_bandwidth_bytes_per_ps: float = field(
        default_factory=lambda: (_DEFAULT_HW.memory_backend("hb_wmem").read_bandwidth_gbs or 100.0) / 1e3
    )
    max_outstanding: int = field(default_factory=lambda: _DEFAULT_HW.memory_backend("lpddr5").max_outstanding)
    sram_capacity_bytes: int = field(default_factory=lambda: _DEFAULT_HW.global_sram_mb * 1024 * 1024)
    sram_bandwidth_bytes_per_ps: float = field(default_factory=lambda: _DEFAULT_HW.global_sram_bandwidth_bytes_per_ps)
    sram_read_latency_ps: int = field(default_factory=lambda: _DEFAULT_HW.global_sram_read_latency_ps)
    sram_write_latency_ps: int = field(default_factory=lambda: _DEFAULT_HW.global_sram_write_latency_ps)
    sram_max_outstanding: int = field(default_factory=lambda: _DEFAULT_HW.global_sram_max_outstanding)
    local_sram_capacity_bytes: int = field(
        default_factory=lambda: _DEFAULT_HW.local_sram_capacity_bytes
    )
    local_sram_banks: int = field(
        default_factory=lambda: _DEFAULT_HW.local_sram_banks
    )
    local_sram_interleave_bytes: int = field(
        default_factory=lambda: _DEFAULT_HW.local_sram_interleave_bytes
    )
    cluster_weight_buffer_capacity_bytes: int = field(
        default_factory=lambda: _DEFAULT_HW.cluster_weight_buffer_capacity_bytes
    )
    cluster_weight_buffer_banks: int = field(
        default_factory=lambda: _DEFAULT_HW.cluster_weight_buffer_banks
    )
    cluster_weight_buffer_interleave_bytes: int = field(
        default_factory=lambda: _DEFAULT_HW.cluster_weight_buffer_interleave_bytes
    )
    hb_wmem_direct_to_local_sram: bool = field(
        default_factory=lambda: _DEFAULT_HW.hb_wmem_direct_to_local_sram
    )
    stage_through_sram: bool = True
    schedule_pattern: str = "WHM"
    warmup_steps: int = 1
    fn_blocks: int = 1
    pe_backend: str = "event_driven"
    scalesim_config: ScaleSimConfig | None = None
    attention_mode: str = "materialized"
    gemm_compute_dtype: str = "int8"
    gemm_element_bytes: int = 1
    static_weight_element_bytes: int = 2
    attention_qk_dtype: str = "int8"
    attention_pv_dtype: str = "int8"
    attention_element_bytes: int = 1
    norm_residual_dtype: str = "bf16"
    kv_cache_dtype: str = "int8"
    attention_kv_tile: int = 64
    shared_lpddr5_2d: bool = False
    lpddr5_capacity_bytes: int | None = None
    lpddr5_resident_bytes: int = 0
    deterministic_cycle_skipping: bool = True
    # Ablation switches used by the reviewer-driven diffusion-machinery study.
    # static_full_compute: bypass the Cache-DiT runtime and execute every
    # (step, branch) as full compute with no cache-state traffic, which is
    # what a static-graph evaluation of the same workload reports.
    # naive_global_cache: keep the W/H/M schedule but share one global cache
    # state across CFG branches (no branch-local versions); stale cross-branch
    # reads are counted instead of being prevented.
    static_full_compute: bool = False
    naive_global_cache: bool = False

    @classmethod
    def from_hardware_config(cls, name: str = "modeled_asic_3d") -> "WanExecutionConfig":
        """Build execution config from a hardware profile."""
        hw = load_hardware_config(name)
        lpddr = hw.memory_backend("lpddr5")
        hb_wmem = hw.memory_backend("hb_wmem")
        return cls(
            tile_m=hw.array_rows,
            tile_n=hw.array_cols,
            tile_k=hw.array_cols,
            cycle_ps=int(1e12 / hw.clock_hz),
            lpddr5_backend=lpddr.backend,
            hb_wmem_backend=hb_wmem.backend,
            memory_latency_ps=lpddr.latency_ps,
            hb_wmem_latency_ps=hb_wmem.latency_ps,
            lpddr5_bandwidth_bytes_per_ps=(lpddr.bandwidth_gbs or 6.4) / 1e3,
            hb_wmem_bandwidth_bytes_per_ps=(hb_wmem.read_bandwidth_gbs or 100.0) / 1e3,
            max_outstanding=lpddr.max_outstanding,
            sram_capacity_bytes=hw.global_sram_mb * 1024 * 1024,
            sram_bandwidth_bytes_per_ps=hw.global_sram_bandwidth_bytes_per_ps,
            sram_read_latency_ps=hw.global_sram_read_latency_ps,
            sram_write_latency_ps=hw.global_sram_write_latency_ps,
            sram_max_outstanding=hw.global_sram_max_outstanding,
            local_sram_capacity_bytes=hw.local_sram_capacity_bytes,
            local_sram_banks=hw.local_sram_banks,
            local_sram_interleave_bytes=hw.local_sram_interleave_bytes,
            cluster_weight_buffer_capacity_bytes=hw.cluster_weight_buffer_capacity_bytes,
            cluster_weight_buffer_banks=hw.cluster_weight_buffer_banks,
            cluster_weight_buffer_interleave_bytes=hw.cluster_weight_buffer_interleave_bytes,
            hb_wmem_direct_to_local_sram=hw.hb_wmem_direct_to_local_sram,
            lpddr5_capacity_bytes=(
                int(lpddr.capacity_gb * 1e9)
                if lpddr.capacity_gb is not None else None
            ),
        )

    @classmethod
    def from_workload_and_hardware(
        cls,
        workload: Any,
        *,
        hardware: Any = "modeled_asic_3d",
    ) -> "WanExecutionConfig":
        """Build the complete execution contract from workload and hardware inputs."""
        from tvsim_core.inputs import load_ai_workload_config

        wl = load_ai_workload_config(workload) if isinstance(workload, str) else workload
        hw = load_hardware_config(hardware) if isinstance(hardware, str) else hardware
        lpddr = hw.memory_backend("lpddr5")
        hb_wmem = hw.memory_backend("hb_wmem")
        attention_modes = {
            "materialized": "materialized",
            "sageattn2pp": "fused_tiled",
        }
        try:
            attention_mode = attention_modes[wl.attention.backend]
        except KeyError as error:
            raise ValueError(
                f"unsupported workload attention backend: {wl.attention.backend!r}"
            ) from error
        return cls(
            tile_m=hw.array_rows,
            tile_n=hw.array_cols,
            tile_k=hw.array_cols,
            cycle_ps=int(1e12 / hw.clock_hz),
            lpddr5_backend=lpddr.backend,
            hb_wmem_backend=hb_wmem.backend,
            memory_latency_ps=lpddr.latency_ps,
            hb_wmem_latency_ps=hb_wmem.latency_ps,
            lpddr5_bandwidth_bytes_per_ps=(lpddr.bandwidth_gbs or 6.4) / 1e3,
            hb_wmem_bandwidth_bytes_per_ps=(hb_wmem.read_bandwidth_gbs or 100.0) / 1e3,
            max_outstanding=lpddr.max_outstanding,
            sram_capacity_bytes=hw.global_sram_mb * 1024 * 1024,
            sram_bandwidth_bytes_per_ps=hw.global_sram_bandwidth_bytes_per_ps,
            sram_read_latency_ps=hw.global_sram_read_latency_ps,
            sram_write_latency_ps=hw.global_sram_write_latency_ps,
            sram_max_outstanding=hw.global_sram_max_outstanding,
            local_sram_capacity_bytes=hw.local_sram_capacity_bytes,
            local_sram_banks=hw.local_sram_banks,
            local_sram_interleave_bytes=hw.local_sram_interleave_bytes,
            cluster_weight_buffer_capacity_bytes=hw.cluster_weight_buffer_capacity_bytes,
            cluster_weight_buffer_banks=hw.cluster_weight_buffer_banks,
            cluster_weight_buffer_interleave_bytes=hw.cluster_weight_buffer_interleave_bytes,
            hb_wmem_direct_to_local_sram=hw.hb_wmem_direct_to_local_sram,
            schedule_pattern=wl.cachedit.schedule_pattern,
            warmup_steps=wl.cachedit.warmup_steps,
            fn_blocks=wl.cachedit.fn_blocks,
            attention_mode=attention_mode,
            gemm_compute_dtype=wl.precision.gemm_compute,
            gemm_element_bytes=wl.precision.bytes_for(wl.precision.gemm_compute),
            static_weight_element_bytes=wl.precision.bytes_for(wl.precision.weight_storage),
            attention_qk_dtype=wl.attention.qk_dtype,
            attention_pv_dtype=wl.attention.pv_dtype,
            attention_element_bytes=max(
                wl.precision.bytes_for(wl.attention.qk_dtype),
                wl.precision.bytes_for(wl.attention.pv_dtype),
            ),
            norm_residual_dtype=wl.precision.norm_residual,
            kv_cache_dtype=wl.precision.kv_cache,
            attention_kv_tile=wl.attention.attn_kv_tile,
            shared_lpddr5_2d=(hb_wmem.capacity_gb or 0) == 0,
            lpddr5_capacity_bytes=(
                int(lpddr.capacity_gb * 1e9)
                if lpddr.capacity_gb is not None else None
            ),
        )

    def __post_init__(self) -> None:
        if min(
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.vector_chunk,
            self.cycle_ps,
            self.tile_buffer_slots,
        ) <= 0:
            raise ValueError("Wan execution tile/cycle parameters must be positive")
        if self.memory_latency_ps < 0:
            raise ValueError("memory_latency_ps must be non-negative")
        if min(
            self.lpddr5_bandwidth_bytes_per_ps,
            self.hb_wmem_bandwidth_bytes_per_ps,
        ) <= 0:
            raise ValueError("off-chip memory bandwidths must be positive")
        if self.max_outstanding <= 0:
            raise ValueError("max_outstanding must be positive")
        if self.sram_capacity_bytes <= 0:
            raise ValueError("sram_capacity_bytes must be positive")
        if self.sram_bandwidth_bytes_per_ps <= 0:
            raise ValueError("sram_bandwidth_bytes_per_ps must be positive")
        if min(self.sram_read_latency_ps, self.sram_write_latency_ps) < 0:
            raise ValueError("SRAM latencies must be non-negative")
        if self.sram_max_outstanding <= 0:
            raise ValueError("sram_max_outstanding must be positive")
        if min(
            self.local_sram_capacity_bytes,
            self.local_sram_banks,
            self.local_sram_interleave_bytes,
        ) <= 0:
            raise ValueError("local SRAM parameters must be positive")
        if set(self.schedule_pattern) - set("WHM"):
            raise ValueError("schedule_pattern may contain only W/H/M")
        if len(self.schedule_pattern) < self.warmup_steps:
            raise ValueError("schedule is shorter than the warmup window")
        if self.schedule_pattern[: self.warmup_steps] != "W" * self.warmup_steps:
            raise ValueError("warmup steps must be represented by W")
        if "W" in self.schedule_pattern[self.warmup_steps :]:
            raise ValueError("W may not appear after the warmup window")
        if self.pe_backend not in {"event_driven", "analytical", "scalesim", "hierarchical"}:
            raise ValueError("pe_backend must be event_driven, analytical, scalesim, or hierarchical")
        if self.memory_timing_mode not in {"operator_envelope", "tile_events"}:
            raise ValueError(
                "memory_timing_mode must be operator_envelope or tile_events"
            )
        if self.memory_timing_mode == "tile_events" and (
            self.coarse_gemm or self.coarse_vector or self.aggregate_folds
        ):
            raise ValueError(
                "tile_events requires coarse_gemm=False, coarse_vector=False, "
                "and aggregate_folds=False"
            )
        if self.pe_backend == "scalesim" and self.scalesim_config is None:
            object.__setattr__(self, "scalesim_config", ScaleSimConfig())
        if self.gemm_compute_dtype not in {"int8", "bf16"}:
            raise ValueError("gemm_compute_dtype must be int8 or bf16")
        if self.attention_qk_dtype not in {"int8", "bf16"}:
            raise ValueError("attention_qk_dtype must be int8 or bf16")
        if self.attention_pv_dtype not in {"int8", "bf16", "fp8"}:
            raise ValueError("attention_pv_dtype must be int8, fp8, or bf16")
        if self.norm_residual_dtype != "bf16":
            raise ValueError("TVSim currently models BF16 nonlinear/residual execution")
        if self.kv_cache_dtype not in {"int8", "bf16"}:
            raise ValueError("kv_cache_dtype must be int8 or bf16")
        if min(
            self.gemm_element_bytes,
            self.static_weight_element_bytes,
            self.attention_element_bytes,
            self.attention_kv_tile,
        ) <= 0:
            raise ValueError("precision byte widths and attention_kv_tile must be positive")
        if self.lpddr5_backend not in {"fixed", "ramulator"}:
            raise ValueError("lpddr5_backend must be fixed or ramulator")
        if self.hb_wmem_backend not in {"fixed", "analytical", "hbm3_proxy"}:
            raise ValueError("hb_wmem_backend must be fixed, analytical, or hbm3_proxy")
        if not 0 < self.fn_blocks:
            raise ValueError("fn_blocks must be positive")
        if self.static_full_compute and self.naive_global_cache:
            raise ValueError("static_full_compute and naive_global_cache are mutually exclusive")
        if self.static_full_compute and (
            self.warmup_steps != len(self.schedule_pattern)
            or self.schedule_pattern != "W" * len(self.schedule_pattern)
        ):
            raise ValueError(
                "static_full_compute requires an all-W schedule whose warmup "
                "window covers every step"
            )


class WanDispatcher(DiTDispatcher):
    """Event-driven dispatcher for one real Wan2.1 transformer block."""

    def __init__(
        self,
        config: WanConfig,
        execution: WanExecutionConfig | None = None,
        *,
        memory_router: MemoryRouter | None = None,
        lpddr5_simulation: Any | None = None,
        hb_wmem_simulation: Any | None = None,
        hb_wmem_hbm3_proxy: bool = False,
        trace_enabled: bool = True,
        resource_graph: Any | None = None,
        scheduler: Any | None = None,
    ) -> None:
        execution = execution or WanExecutionConfig()
        if resource_graph is not None and scheduler is None:
            scheduler = RoundRobinScheduler(resource_graph.num_cores)
        block_workloads = (build_wan_block(config, block_index=0),)
        lowering = LoweringConfig(
            tile_m=execution.tile_m,
            tile_n=execution.tile_n,
            tile_k=execution.tile_k,
            vector_chunk=execution.vector_chunk,
            element_bytes=config.element_bytes,
            gemm_element_bytes=execution.gemm_element_bytes,
            static_weight_element_bytes=execution.static_weight_element_bytes,
            attention_element_bytes=execution.attention_element_bytes,
            aggregate_folds=execution.aggregate_folds,
            coarse_vector=execution.coarse_vector,
            coarse_gemm=execution.coarse_gemm,
            coarse_partitions=(
                resource_graph.num_cores if resource_graph is not None else 1
            ),
            memory_timing_mode=execution.memory_timing_mode,
            tile_buffer_slots=execution.tile_buffer_slots,
            attention_mode=execution.attention_mode,
            shared_lpddr5_2d=execution.shared_lpddr5_2d,
            stage_through_sram=execution.stage_through_sram,
            sram_capacity_bytes=execution.sram_capacity_bytes,
            q_block_size=execution.tile_m,
            kv_block_size=execution.attention_kv_tile,
            local_sram_capacity_bytes=execution.local_sram_capacity_bytes,
            local_sram_banks=execution.local_sram_banks,
            local_sram_interleave_bytes=execution.local_sram_interleave_bytes,
            cluster_weight_buffer_capacity_bytes=execution.cluster_weight_buffer_capacity_bytes,
            cluster_weight_buffer_banks=execution.cluster_weight_buffer_banks,
            cluster_weight_buffer_interleave_bytes=execution.cluster_weight_buffer_interleave_bytes,
            hb_wmem_direct_to_local_sram=execution.hb_wmem_direct_to_local_sram,
        )
        if memory_router is None:
            memory_router = MemoryRouter(
                create_memory_backends(
                    lpddr5_backend=execution.lpddr5_backend,
                    hb_wmem_backend=execution.hb_wmem_backend,
                    fixed_latency_ps={
                        "HB-WMEM": execution.hb_wmem_latency_ps,
                        "LPDDR5": execution.memory_latency_ps,
                    },
                    bandwidth_bytes_per_ps={
                        "HB-WMEM": execution.hb_wmem_bandwidth_bytes_per_ps,
                        "LPDDR5": execution.lpddr5_bandwidth_bytes_per_ps,
                    },
                    max_outstanding=execution.max_outstanding,
                    memory_cycle_ps=execution.cycle_ps,
                    lpddr5_simulation=lpddr5_simulation,
                    hb_wmem_simulation=hb_wmem_simulation,
                    hb_wmem_hbm3_proxy=hb_wmem_hbm3_proxy,
                    sram_capacity_bytes=execution.sram_capacity_bytes,
                    sram_bandwidth_bytes_per_ps=execution.sram_bandwidth_bytes_per_ps,
                    sram_read_latency_ps=execution.sram_read_latency_ps,
                    sram_write_latency_ps=execution.sram_write_latency_ps,
                    sram_max_outstanding=execution.sram_max_outstanding,
                    lpddr5_capacity_bytes=execution.lpddr5_capacity_bytes,
                    lpddr5_resident_bytes=execution.lpddr5_resident_bytes,
                )
            )
        super().__init__(
            block_workloads,
            lowering,
            execution.cycle_ps,
            memory_router,
            pe_backend_factory=lambda task_count: make_pe_backend(
                execution.pe_backend,
                rows=execution.tile_m,
                cols=execution.tile_n,
                cycle_ps=execution.cycle_ps,
                issue_queue_depth=max(1, task_count),
                completion_queue_depth=max(1, task_count),
                scalesim_config=execution.scalesim_config,
                element_bytes=execution.gemm_element_bytes,
            ),
            trace_enabled=trace_enabled,
            resource_graph=resource_graph,
            scheduler=scheduler,
        )
        self.config = config
        self.execution = execution

    def _cache_refs(self, branch: int) -> dict[str, CacheTensorRef]:
        tensor_bytes = self.config.visual_tokens * self.config.hidden * self.config.element_bytes
        branch_base = 0x100000 + branch * 0x10000
        return {
            name: CacheTensorRef(name, branch_base + index * 0x1000, tensor_bytes, self.config.dtype)
            for index, name in enumerate(("Fn", "Mn", "RMn"))
        }

    def run(self) -> DispatchResult:
        self._trace.clear()
        self._trace_sequence = 0
        self._operator_executions.clear()
        self._operator_timing.clear()
        self._explicit_block_executions = 0
        self._cycle_skipped_block_executions = 0
        static_full_compute = self.execution.static_full_compute
        naive_global_cache = self.execution.naive_global_cache
        decisions = {
            (step, branch): ("hit" if state == "H" else "miss")
            for step, state in enumerate(self.execution.schedule_pattern)
            if state != "W"
            for branch in range(self.config.cfg_branches)
        }
        runtime = CacheDiTRuntime(
            CacheDiTConfig(
                self.execution.warmup_steps,
                self.execution.fn_blocks,
                self.config.blocks,
            ),
            ReplayDecisionProvider(decisions),
        )
        accumulator = _RunAccumulator()
        executed = {state: 0 for state in "WHM"}
        block_iteration = 0
        cache_executions: list[CacheExecution] = []
        persistent_kernel = EventKernel(trace_enabled=self.trace_enabled)
        persistent_marker = _TraceMarker()
        persistent_kernel.register(persistent_marker)
        self.memory_router.register_backends(persistent_kernel)
        persistent_kernel.register(self._local_sram)
        persistent_kernel.register(self._rf)
        if self._weight_buffer is not None:
            persistent_kernel.register(self._weight_buffer)
        if self.resource_graph is not None:
            self.resource_graph.register(persistent_kernel)
        persistent_component_names = persistent_kernel.component_names

        def run_repeated_blocks(count: int, execution_state: str) -> None:
            nonlocal block_iteration
            # Include the initial quiescent state as a valid transition
            # boundary.  This lets a proven first-block cycle be reused for
            # subsequent identical blocks, while the first block itself is
            # always executed with the complete full-event path.
            try:
                previous_boundary = capture_cycle_boundary(
                    persistent_kernel, persistent_component_names
                )
                previous_accumulator = _accumulator_snapshot(accumulator)
                previous_operator_counts = dict(self._operator_executions)
            except CycleSkipRejected:
                previous_boundary = None
                previous_accumulator = None
                previous_operator_counts = None
            completed = 0
            while completed < count:
                explicit_iteration = block_iteration
                prefix = f"iter{explicit_iteration}."
                self._simulate_block(
                    0,
                    step,
                    branch,
                    accumulator,
                    id_prefix=prefix,
                    kernel=persistent_kernel,
                )
                self._explicit_block_executions += 1
                executed[execution_state] += 1
                block_iteration += 1
                completed += 1
                persistent_kernel.prune_ready_tokens()

                if (
                    not self.execution.deterministic_cycle_skipping
                    or self.trace_enabled
                    or completed >= count
                ):
                    continue
                try:
                    current_boundary = capture_cycle_boundary(
                        persistent_kernel, persistent_component_names
                    )
                except CycleSkipRejected:
                    previous_boundary = None
                    previous_accumulator = None
                    previous_operator_counts = None
                    continue
                current_accumulator = _accumulator_snapshot(accumulator)
                current_operator_counts = dict(self._operator_executions)
                if previous_boundary is not None:
                    requested = count - completed
                    skipped = fast_forward_cycles(
                        persistent_kernel,
                        previous_boundary,
                        current_boundary,
                        requested,
                    )
                    if skipped:
                        assert previous_accumulator is not None
                        assert previous_operator_counts is not None
                        cycle_time_ps = (
                            current_boundary.now_ps - previous_boundary.now_ps
                        )
                        _fast_forward_accumulator(
                            accumulator,
                            previous_accumulator,
                            current_accumulator,
                            skipped,
                        )
                        _fast_forward_counter_map(
                            self._operator_executions,
                            previous_operator_counts,
                            current_operator_counts,
                            skipped,
                        )
                        template_prefix = f"iter{explicit_iteration}."
                        template_windows = {
                            op_id: window
                            for op_id, window in self._operator_timing.items()
                            if op_id.startswith(template_prefix)
                        }
                        for repetition in range(1, skipped + 1):
                            target_prefix = (
                                f"iter{explicit_iteration + repetition}."
                            )
                            time_shift = repetition * cycle_time_ps
                            for op_id, (start_ps, end_ps) in template_windows.items():
                                shifted_id = op_id.replace(
                                    template_prefix, target_prefix, 1
                                )
                                self._operator_timing[shifted_id] = (
                                    start_ps + time_shift,
                                    end_ps + time_shift,
                                )
                        executed[execution_state] += skipped
                        self._cycle_skipped_block_executions += skipped
                        block_iteration += skipped
                        completed += skipped
                        current_boundary = capture_cycle_boundary(
                            persistent_kernel, persistent_component_names
                        )
                        current_accumulator = _accumulator_snapshot(accumulator)
                        current_operator_counts = dict(self._operator_executions)
                previous_boundary = current_boundary
                previous_accumulator = current_accumulator
                previous_operator_counts = current_operator_counts

        naive_last_committer: int | None = None
        naive_stale_hit_executions = 0
        naive_stale_tensor_loads = 0
        for step, state in enumerate(self.execution.schedule_pattern):
            for branch in range(self.config.cfg_branches):
                if static_full_compute:
                    # Static-graph ablation: every step is evaluated as full
                    # compute and no Cache-DiT state traffic exists.
                    run_repeated_blocks(self.config.blocks, "W")
                    continue
                # The naive global-flag ablation shares one cache-state slot
                # (and one physical allocation) across CFG branches, so a
                # branch can bind tensors another branch produced.
                state_branch = 0 if naive_global_cache else branch
                refs = self._cache_refs(state_branch)
                execution = runtime.execute_step(
                    step,
                    state_branch,
                    judge_score=0.0,
                    new_state=refs if state in {"W", "M"} else None,
                )
                if naive_global_cache:
                    if execution.path is CachePath.HIT:
                        if naive_last_committer is not None and naive_last_committer != branch:
                            naive_stale_hit_executions += 1
                            naive_stale_tensor_loads += sum(
                                1
                                for action in execution.actions
                                if action.startswith("load_")
                            )
                    else:
                        naive_last_committer = branch
                cache_executions.append(execution)
                for action in execution.actions:
                    if action.startswith(("load_", "store_")):
                        self._simulate_cache_traffic(
                            execution, runtime, action, accumulator,
                            kernel=persistent_kernel,
                            id_suffix=f".nb{branch}" if naive_global_cache else "",
                        )
                    elif action == "run_all_blocks":
                        run_repeated_blocks(self.config.blocks, state)
                    elif action == "run_Fn_blocks":
                        run_repeated_blocks(self.execution.fn_blocks, state)
                    elif action == "run_remaining_blocks":
                        run_repeated_blocks(
                            self.config.blocks - self.execution.fn_blocks,
                            state,
                        )

        return self._build_result(
            accumulator,
            executed,
            tuple(cache_executions),
            naive_stale=(naive_stale_hit_executions, naive_stale_tensor_loads),
        )
def run_tiny_dit(config_or_path: TinyDiTConfig | str | Path, **kwargs: Any) -> DispatchResult:
    config = (
        config_or_path
        if isinstance(config_or_path, TinyDiTConfig)
        else load_tiny_dit(config_or_path)
    )
    return TinyDiTDispatcher(config, **kwargs).run()


def run_wan(
    config_or_path: WanConfig | str | Path,
    execution: WanExecutionConfig | None = None,
    *,
    resource_graph: Any | None = None,
    scheduler: Any | None = None,
    **kwargs: Any,
) -> DispatchResult:
    if isinstance(config_or_path, WanConfig):
        config = config_or_path
    else:
        from tvsim_core.ir_generator.wan import load_wan

        config = load_wan(config_or_path)
    return WanDispatcher(
        config, execution, resource_graph=resource_graph, scheduler=scheduler, **kwargs
    ).run()
