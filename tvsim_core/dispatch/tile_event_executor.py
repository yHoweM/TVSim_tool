"""Asynchronous tile-level data movement and compute execution.

Each task advances through the modeled memory hierarchy using completion tokens.
Finite per-core buffer slots bound the number of in-flight task pipelines, while
the existing DMA, NoC, SRAM, RF, PE, and vector resources provide their own
queueing and backpressure.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from collections.abc import Iterator
from typing import Any, Iterable

from tvsim_core.engine.event import Accepted, EventPriority, Retry
from tvsim_core.dispatch.streaming_residency import RegionAccess, StreamingResidencyManager
from tvsim_core.lowering.task_memory import (
    BufferKind,
    MemorySpan,
    OperatorBuffer,
    TaskMemorySchedule,
    TaskOperandAccess,
)
from tvsim_core.lowering.gemm import GemmTile
from tvsim_core.lowering.task_stream import StreamTask, StreamingAssignment
from tvsim_core.memory.interface import MemoryRequest, MemorySpace


@dataclass(frozen=True, slots=True)
class BufferBinding:
    buffer: OperatorBuffer
    base_address: int
    backing_memory_space: MemorySpace | None = None
    offchip_write_space: MemorySpace | None = None


@dataclass(slots=True)
class _TaskState:
    task: Any
    schedule: TaskMemorySchedule
    core_index: int
    slot_index: int
    local_operand_spans: list[MemorySpan] = field(default_factory=list)
    resident_accesses: list[RegionAccess] = field(default_factory=list)
    output_accesses: list[RegionAccess] = field(default_factory=list)
    direct_onchip_sources: list[tuple[Any, int, int, MemorySpace]] = field(
        default_factory=list
    )
    producer_operands: list[TaskOperandAccess] = field(default_factory=list)
    result_local_spans: tuple[MemorySpan, ...] = ()


@dataclass(slots=True)
class _Group:
    remaining: int
    next_kind: str
    task_id: str


class TileEventExecutor:
    """Drive one lowered operator through task-level hardware events."""

    def __init__(
        self,
        *,
        name: str,
        operator: Any,
        assignments: dict[str, int] | StreamingAssignment,
        bindings: dict[str, BufferBinding],
        resource_graph: Any,
        memory_router: Any,
        residency: StreamingResidencyManager,
        weight_buffer: Any | None,
        direct_weight_to_local_sram: bool,
        buffer_slots_per_core: int,
        marker: Any,
    ) -> None:
        if buffer_slots_per_core <= 0:
            raise ValueError("buffer_slots_per_core must be positive")
        if operator.task_memory_schedule is None:
            raise ValueError(f"{operator.op_id}: missing task memory schedule")
        self.name = name
        self.operator = operator
        self.assignments = assignments
        self.bindings = bindings
        self.rg = resource_graph
        self.memory_router = memory_router
        self.residency = residency
        self.weight_buffer = weight_buffer
        self.direct_weight_to_local_sram = direct_weight_to_local_sram
        self.buffer_slots_per_core = buffer_slots_per_core
        self.marker = marker
        self._sequence = 0
        self._group_sequence = 0
        self._groups: dict[str, _Group] = {}
        self._states: dict[str, _TaskState] = {}
        self._result_local_spans: dict[str, tuple[MemorySpan, ...]] = {}
        self._result_allocations: dict[str, tuple[int, int, int]] = {}
        self._completed_tasks: set[str] = set()
        self._completion_remaining_consumers: dict[str, int] = {}
        self._streaming = isinstance(assignments, StreamingAssignment)
        self._stream_completed = False
        self.completed_task_count = 0
        self.peak_resident_task_count = 0
        self._result_waiters: list[list[str]] = [
            [] for _ in range(resource_graph.num_cores)
        ]
        self._result_waiter_sequence = 0
        self.local_result_capacity_stalls = 0
        self.local_result_peak_bytes = 0
        self._local_result_used_bytes = 0
        self.offchip_read_bytes: dict[MemorySpace, int] = {}
        self.offchip_write_bytes: dict[MemorySpace, int] = {}
        self._pending_by_core: list[deque[tuple[Any, TaskMemorySchedule]]] = [
            deque() for _ in range(resource_graph.num_cores)
        ]
        self._available_slots: list[deque[int]] = [
            deque(range(buffer_slots_per_core)) for _ in range(resource_graph.num_cores)
        ]
        self._task_iterators: list[Iterator[StreamTask] | None] = [
            None for _ in range(resource_graph.num_cores)
        ]
        self._source_exhausted = [False for _ in range(resource_graph.num_cores)]
        if self._streaming:
            assert isinstance(assignments, StreamingAssignment)
            self._producer_remaining_consumers: dict[str, int] = {}
            for core_index in range(resource_graph.num_cores):
                self._task_iterators[core_index] = assignments.iter_core(core_index)
            max_external_input_bytes = assignments.source.max_external_input_bytes
            max_result_bytes = assignments.source.max_result_bytes
        else:
            assert isinstance(assignments, dict)
            schedule_by_id = operator.task_memory_schedule.task_map()
            self._producer_remaining_consumers = {
                task_id: 0 for task_id in schedule_by_id
            }
            for schedule in operator.task_memory_schedule.tasks:
                for producer in {
                    operand.producer_task_id
                    for operand in schedule.operands
                    if operand.producer_task_id is not None
                }:
                    if producer not in self._producer_remaining_consumers:
                        raise ValueError(
                            f"{operator.op_id}: task {schedule.task_id} references "
                            f"unknown local producer {producer}"
                        )
                    self._producer_remaining_consumers[producer] += 1
            max_external_input_bytes = max(
                (
                    sum(
                        operand.size_bytes
                        for operand in schedule.operands
                        if operand.buffer_id is not None
                    )
                    for schedule in operator.task_memory_schedule.tasks
                ),
                default=0,
            )
            max_result_bytes = max(
                (
                    schedule.result.size_bytes
                    for schedule in operator.task_memory_schedule.tasks
                ),
                default=0,
            )
        self._slot_bytes = max(1, max_external_input_bytes)
        self._result_pool_start = self._slot_bytes * buffer_slots_per_core
        self._result_free_segments: list[list[tuple[int, int]]] = []
        for core in resource_graph.cores:
            result_capacity = core.local_sram.capacity_bytes - self._result_pool_start
            if result_capacity < max_result_bytes:
                raise ValueError(
                    f"{operator.op_id}: local SRAM cannot hold {buffer_slots_per_core} "
                    f"operand slots of {self._slot_bytes} B and one "
                    f"{max_result_bytes} B result"
                )
            self._result_free_segments.append(
                [(self._result_pool_start, result_capacity)]
            )
        if self._streaming:
            self.completion_tokens = (f"{self.name}.operator_done",)
        else:
            assert isinstance(assignments, dict)
            for task in operator.tasks:
                task_id = self._task_id(task)
                try:
                    core_index = assignments[task_id]
                    schedule = schedule_by_id[task_id]
                except KeyError as error:
                    raise ValueError(
                        f"{operator.op_id}: incomplete task assignment/schedule"
                    ) from error
                self._pending_by_core[core_index].append((task, schedule))
            for schedule in operator.task_memory_schedule.tasks:
                consumer_core = assignments[schedule.task_id]
                for operand in schedule.operands:
                    if operand.producer_task_id is None:
                        continue
                    producer_core = assignments[operand.producer_task_id]
                    if producer_core != consumer_core:
                        raise ValueError(
                            f"{operator.op_id}: local value crosses core boundary from "
                            f"{operand.producer_task_id} to {schedule.task_id}"
                        )
            self.completion_tokens = tuple(
                self._pipeline_completion_token(self._task_id(task))
                for task in operator.tasks
            )

    @staticmethod
    def _task_id(task: Any) -> str:
        return getattr(task, "tile_id", None) or task.instruction_id

    @staticmethod
    def _pipeline_completion_token(task_id: str) -> str:
        return f"{task_id}.data_path_done"

    @staticmethod
    def _local_result_token(task_id: str) -> str:
        return f"{task_id}.local_result_ready"

    def start(self, kernel: Any) -> None:
        for core_index in range(self.rg.num_cores):
            self._fill_core_slots(core_index, kernel)

    def _fill_core_slots(self, core_index: int, kernel: Any) -> None:
        queue = self._pending_by_core[core_index]
        slots = self._available_slots[core_index]
        while slots:
            stream_item: StreamTask | None = None
            if self._streaming:
                if self._source_exhausted[core_index]:
                    break
                iterator = self._task_iterators[core_index]
                assert iterator is not None
                try:
                    stream_item = next(iterator)
                except StopIteration:
                    self._source_exhausted[core_index] = True
                    break
                task, schedule = stream_item.task, stream_item.schedule
                task_id = self._task_id(task)
                if task_id != schedule.task_id:
                    raise ValueError(
                        f"{self.operator.op_id}: streamed task/schedule id mismatch"
                    )
                if task_id in self._producer_remaining_consumers:
                    raise ValueError(f"{self.operator.op_id}: duplicate streamed task {task_id}")
                self._producer_remaining_consumers[task_id] = (
                    stream_item.result_consumer_count
                )
                self._completion_remaining_consumers[task_id] = (
                    stream_item.completion_consumer_count
                )
            else:
                if not queue:
                    break
                task, schedule = queue.popleft()
            slot = slots.popleft()
            task_id = self._task_id(task)
            state = _TaskState(task, schedule, core_index, slot)
            self._states[task_id] = state
            resident = len(self._states) + sum(
                len(pending) for pending in self._pending_by_core
            )
            self.peak_resident_task_count = max(
                self.peak_resident_task_count, resident
            )
            kernel.schedule(
                kernel.now_ps,
                self.name,
                "start_task",
                task_id,
                priority=EventPriority.DISPATCH,
            )
        self._maybe_complete_stream(kernel)

    def _maybe_complete_stream(self, kernel: Any) -> None:
        if (
            self._streaming
            and not self._stream_completed
            and all(self._source_exhausted)
            and not self._states
        ):
            self._stream_completed = True
            kernel.produce_token(self.completion_tokens[0])

    def _slot_base(self, state: _TaskState) -> tuple[int, int]:
        return state.slot_index * self._slot_bytes, self._slot_bytes

    def _allocate_local_result(self, core_index: int, size_bytes: int) -> int | None:
        free = self._result_free_segments[core_index]
        for index, (address, available) in enumerate(free):
            if available < size_bytes:
                continue
            if available == size_bytes:
                free.pop(index)
            else:
                free[index] = (address + size_bytes, available - size_bytes)
            self._local_result_used_bytes += size_bytes
            self.local_result_peak_bytes = max(
                self.local_result_peak_bytes, self._local_result_used_bytes
            )
            return address
        return None

    def _free_local_result(self, task_id: str, kernel: Any) -> None:
        allocation = self._result_allocations.pop(task_id, None)
        if allocation is None:
            return
        core_index, address, size_bytes = allocation
        free = self._result_free_segments[core_index]
        free.append((address, size_bytes))
        free.sort()
        merged: list[tuple[int, int]] = []
        for start, length in free:
            if merged and merged[-1][0] + merged[-1][1] == start:
                previous_start, previous_length = merged[-1]
                merged[-1] = (previous_start, previous_length + length)
            else:
                merged.append((start, length))
        self._result_free_segments[core_index] = merged
        self._local_result_used_bytes -= size_bytes
        self._result_local_spans.pop(task_id, None)
        if self._streaming:
            local_token = self._local_result_token(task_id)
            if kernel.token(local_token).ready:
                kernel.retire_token(local_token)
            self._producer_remaining_consumers.pop(task_id, None)
            self._completed_tasks.discard(task_id)
        waiters, self._result_waiters[core_index] = (
            self._result_waiters[core_index],
            [],
        )
        for token in waiters:
            if not kernel.token(token).ready:
                kernel.produce_ephemeral_token(token)

    def _release_result_if_dead(self, task_id: str, kernel: Any) -> None:
        if (
            task_id in self._completed_tasks
            and self._producer_remaining_consumers[task_id] == 0
        ):
            self._free_local_result(task_id, kernel)

    def _retire_completed_dependencies(self, state: _TaskState, kernel: Any) -> None:
        if not self._streaming:
            return
        producers = {
            str(operand.producer_task_id)
            for operand in state.schedule.operands
            if operand.producer_task_id is not None
        }
        producers.update(
            token[:-5]
            for token in getattr(state.task, "depends_on", ())
            if token.endswith(".done") and token[:-5] in self._completion_remaining_consumers
        )
        for producer in producers:
            remaining = self._completion_remaining_consumers[producer] - 1
            if remaining < 0:
                raise RuntimeError(f"{producer}: compute consumer count underflow")
            if remaining:
                self._completion_remaining_consumers[producer] = remaining
                continue
            self._completion_remaining_consumers.pop(producer)
            token = f"{producer}.done"
            if kernel.token(token).ready:
                kernel.retire_token(token)

    def _transaction_spans(
        self,
        spans: Iterable[MemorySpan],
        *,
        base_address: int,
    ) -> tuple[MemorySpan, ...]:
        transaction_bytes = self.residency.transaction_bytes
        chunks: list[MemorySpan] = []
        for span in spans:
            offset = 0
            while offset < span.size_bytes:
                address = base_address + span.offset_bytes + offset
                bytes_to_boundary = transaction_bytes - (address % transaction_bytes)
                size = min(bytes_to_boundary, span.size_bytes - offset)
                chunks.append(MemorySpan(span.offset_bytes + offset, size))
                offset += size
        return tuple(chunks)

    def _new_request(
        self,
        *,
        task_id: str,
        stage: str,
        address: int,
        size_bytes: int,
        is_write: bool,
        memory_space: MemorySpace = MemorySpace.GLOBAL_SRAM,
    ) -> MemoryRequest:
        sequence = self._sequence
        self._sequence += 1
        token = f"{self.name}.{stage}.{sequence}.done"
        return MemoryRequest(
            request_id=f"{task_id}.{stage}.{sequence}",
            address=address,
            size_bytes=size_bytes,
            is_write=is_write,
            completion_token=token,
            memory_space=memory_space,
        )

    def _issue_or_retry(
        self,
        resource: Any,
        request: Any,
        group_id: str,
        kernel: Any,
    ) -> None:
        result = resource.try_accept(request, kernel.now_ps, kernel)
        if isinstance(result, Accepted):
            kernel.schedule_after_token(
                result.completion_token,
                self.name,
                "group_member_done",
                group_id,
                priority=EventPriority.COMPLETION,
                consume=not isinstance(request, RegionAccess),
            )
            return
        if not isinstance(result, Retry):
            raise TypeError(f"{resource.name}: invalid acceptance result {result!r}")
        kernel.schedule_after_token(
            result.wakeup_token,
            self.name,
            "retry_request",
            (resource, request, group_id),
            priority=EventPriority.ISSUE,
        )

    def _start_group(
        self,
        requests: Iterable[tuple[Any, Any]],
        *,
        next_kind: str,
        task_id: str,
        kernel: Any,
    ) -> None:
        request_tuple = tuple(requests)
        if not request_tuple:
            kernel.schedule(
                kernel.now_ps,
                self.name,
                next_kind,
                task_id,
                priority=EventPriority.DISPATCH,
            )
            return
        group_id = f"{self.name}.group{self._group_sequence}"
        self._group_sequence += 1
        self._groups[group_id] = _Group(len(request_tuple), next_kind, task_id)
        for resource, request in request_tuple:
            self._issue_or_retry(resource, request, group_id, kernel)

    def _wait_for_tokens(
        self,
        tokens: Iterable[str],
        *,
        next_kind: str,
        task_id: str,
        kernel: Any,
    ) -> None:
        token_tuple = tuple(dict.fromkeys(tokens))
        if not token_tuple:
            kernel.schedule(
                kernel.now_ps,
                self.name,
                next_kind,
                task_id,
                priority=EventPriority.DISPATCH,
            )
            return
        group_id = f"{self.name}.group{self._group_sequence}"
        self._group_sequence += 1
        self._groups[group_id] = _Group(len(token_tuple), next_kind, task_id)
        for token in token_tuple:
            kernel.schedule_after_token(
                token,
                self.name,
                "group_member_done",
                group_id,
                priority=EventPriority.COMPLETION,
            )

    def _source_resource(self, binding: BufferBinding, core_index: int) -> Any | None:
        if binding.buffer.kind != BufferKind.STATIC_WEIGHT:
            return self.rg.system_dma_channels[core_index]
        if self.direct_weight_to_local_sram:
            return None
        if self.weight_buffer is not None:
            return self.weight_buffer
        return self.rg.system_dma_channels[core_index]

    def _start_task(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        slot_base, slot_bytes = self._slot_base(state)
        local_offset = 0
        acquire_requests: list[tuple[Any, Any]] = []
        for operand in state.schedule.operands:
            if operand.buffer_id is None:
                state.producer_operands.append(operand)
                continue
            binding = self.bindings[operand.buffer_id]
            for span_index, span in enumerate(
                self._transaction_spans(
                    operand.spans,
                    base_address=binding.base_address,
                )
            ):
                if local_offset + span.size_bytes > slot_bytes:
                    raise ValueError(
                        f"{task_id}: operand working set exceeds one local-SRAM buffer slot"
                    )
                local_span = MemorySpan(slot_base + local_offset, span.size_bytes)
                state.local_operand_spans.append(local_span)
                local_offset += span.size_bytes
                source_address = binding.base_address + span.offset_bytes
                if binding.backing_memory_space is not None:
                    if (
                        binding.buffer.kind == BufferKind.STATIC_WEIGHT
                        and self.direct_weight_to_local_sram
                    ):
                        request = self._new_request(
                            task_id=task_id,
                            stage="direct_offchip_read",
                            address=source_address,
                            size_bytes=span.size_bytes,
                            is_write=False,
                            memory_space=binding.backing_memory_space,
                        )
                        acquire_requests.append((self.memory_router, request))
                        self.offchip_read_bytes[binding.backing_memory_space] = (
                            self.offchip_read_bytes.get(binding.backing_memory_space, 0)
                            + span.size_bytes
                        )
                        continue
                    target = (
                        "weight_buffer"
                        if binding.buffer.kind == BufferKind.STATIC_WEIGHT
                        and self.weight_buffer is not None
                        else "global_sram"
                    )
                    access = RegionAccess(
                        access_id=(
                            f"{self.name}.{task_id}.{operand.value_id}."
                            f"{span_index}.{self._sequence}"
                        ),
                        tensor_id=binding.buffer.tensor_id or binding.buffer.buffer_id,
                        tensor_offset_bytes=span.offset_bytes,
                        backing_address=source_address,
                        size_bytes=span.size_bytes,
                        memory_space=binding.backing_memory_space,
                        target=target,
                        core_index=state.core_index,
                    )
                    self._sequence += 1
                    state.resident_accesses.append(access)
                    acquire_requests.append((self.residency, access))
                    continue
                source = self._source_resource(binding, state.core_index)
                if source is None:
                    raise RuntimeError(
                        f"{task_id}: direct weight source has no off-chip binding"
                    )
                state.direct_onchip_sources.append(
                    (source, source_address, span.size_bytes, MemorySpace.GLOBAL_SRAM)
                )
        self._start_group(
            acquire_requests,
            next_kind="read_source_operands",
            task_id=task_id,
            kernel=kernel,
        )

    def _read_source_operands(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        requests: list[tuple[Any, MemoryRequest]] = []
        for access in state.resident_accesses:
            resource = (
                self.weight_buffer
                if access.target == "weight_buffer"
                else self.rg.system_dma_channels[state.core_index]
            )
            requests.append(
                (
                    resource,
                    self._new_request(
                        task_id=task_id,
                        stage="resident_source_read",
                        address=self.residency.physical_address(access),
                        size_bytes=access.size_bytes,
                        is_write=False,
                        memory_space=(
                            MemorySpace.HB_WMEM
                            if access.target == "weight_buffer"
                            else MemorySpace.GLOBAL_SRAM
                        ),
                    ),
                )
            )
        for resource, address, size_bytes, memory_space in state.direct_onchip_sources:
            requests.append(
                (
                    resource,
                    self._new_request(
                        task_id=task_id,
                        stage="resident_source_read",
                        address=address,
                        size_bytes=size_bytes,
                        is_write=False,
                        memory_space=memory_space,
                    ),
                )
            )
        self._start_group(
            requests,
            next_kind="stage_local_operands",
            task_id=task_id,
            kernel=kernel,
        )

    def _stage_local_operands(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        for access in state.resident_accesses:
            self.residency.release(access, kernel)
        state.resident_accesses.clear()
        local_dma = self.rg.cores[state.core_index].local_dma
        requests = [
            (
                local_dma,
                self._new_request(
                    task_id=task_id,
                    stage="local_stage",
                    address=span.offset_bytes,
                    size_bytes=span.size_bytes,
                    is_write=True,
                ),
            )
            for span in state.local_operand_spans
        ]
        self._start_group(
            requests,
            next_kind="wait_for_resident_operands",
            task_id=task_id,
            kernel=kernel,
        )

    def _wait_for_resident_operands(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        self._wait_for_tokens(
            (
                self._local_result_token(str(operand.producer_task_id))
                for operand in state.producer_operands
            ),
            next_kind="read_local_operands",
            task_id=task_id,
            kernel=kernel,
        )

    def _read_local_operands(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        local_spans = list(state.local_operand_spans)
        for operand in state.producer_operands:
            producer = str(operand.producer_task_id)
            try:
                producer_spans = self._result_local_spans[producer]
            except KeyError as error:
                raise RuntimeError(f"{task_id}: producer {producer} has no local result") from error
            if len(producer_spans) != 1:
                raise RuntimeError(
                    f"{producer}: local result must use one contiguous allocation"
                )
            producer_base = producer_spans[0].offset_bytes
            producer_size = producer_spans[0].size_bytes
            for span in operand.spans:
                if span.offset_bytes + span.size_bytes > producer_size:
                    raise RuntimeError(
                        f"{task_id}: local read exceeds producer {producer} result"
                    )
                local_spans.append(
                    MemorySpan(producer_base + span.offset_bytes, span.size_bytes)
                )
        local_sram = self.rg.cores[state.core_index].local_sram
        requests = [
            (
                local_sram,
                self._new_request(
                    task_id=task_id,
                    stage="local_read",
                    address=span.offset_bytes,
                    size_bytes=span.size_bytes,
                    is_write=False,
                ),
            )
            for span in local_spans
        ]
        self._start_group(
            requests,
            next_kind="local_operands_ready",
            task_id=task_id,
            kernel=kernel,
        )

    def _local_operands_ready(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        for producer in {
            str(operand.producer_task_id) for operand in state.producer_operands
        }:
            self._producer_remaining_consumers[producer] -= 1
            if self._producer_remaining_consumers[producer] < 0:
                raise RuntimeError(f"{producer}: local consumer count underflow")
            self._release_result_if_dead(producer, kernel)
        kernel.schedule(
            kernel.now_ps,
            self.name,
            "write_register_file",
            task_id,
            priority=EventPriority.DISPATCH,
        )

    def _write_register_file(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        total_bytes = state.schedule.input_bytes
        rf = self.rg.cores[state.core_index].rf
        request = self._new_request(
            task_id=task_id,
            stage="rf_load",
            address=0,
            size_bytes=total_bytes,
            is_write=True,
        )
        self._start_group(
            ((rf, request),),
            next_kind="issue_compute",
            task_id=task_id,
            kernel=kernel,
        )

    def _issue_compute(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        core = self.rg.cores[state.core_index]
        producer_compute_tokens = tuple(
            f"{operand.producer_task_id}.done"
            for operand in state.producer_operands
        )
        task = replace(
            state.task,
            depends_on=tuple(
                dict.fromkeys((*getattr(state.task, "depends_on", ()), *producer_compute_tokens))
            ),
        )
        resource = core.pe if isinstance(task, GemmTile) else core.vector
        result = resource.try_accept(task, kernel.now_ps, kernel)
        if isinstance(result, Retry):
            kernel.schedule_after_token(
                result.wakeup_token,
                self.name,
                "issue_compute",
                task_id,
                priority=EventPriority.ISSUE,
            )
            return
        if not isinstance(result, Accepted):
            raise TypeError(f"{resource.name}: invalid acceptance result {result!r}")
        payload = {"parent_op": self.operator.op_id}
        if isinstance(task, GemmTile):
            payload["tile_id"] = task_id
            kind = "tile_issue"
        else:
            payload["instruction_id"] = task_id
            kind = "vector_issue"
        kernel.schedule(kernel.now_ps, self.marker.name, kind, payload, EventPriority.ISSUE)
        kernel.schedule_after_token(
            result.completion_token,
            self.name,
            "read_register_file",
            task_id,
            priority=EventPriority.COMPLETION,
        )

    def _read_register_file(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        rf = self.rg.cores[state.core_index].rf
        request = self._new_request(
            task_id=task_id,
            stage="rf_drain",
            address=0,
            size_bytes=state.schedule.result.size_bytes,
            is_write=False,
        )
        self._start_group(
            ((rf, request),),
            next_kind="write_local_result",
            task_id=task_id,
            kernel=kernel,
        )

    def _write_local_result(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        result = state.schedule.result
        base = self._allocate_local_result(state.core_index, result.size_bytes)
        if base is None:
            self.local_result_capacity_stalls += 1
            token = f"{self.name}.local_result_credit.{self._result_waiter_sequence}"
            self._result_waiter_sequence += 1
            kernel.token(token)
            self._result_waiters[state.core_index].append(token)
            kernel.schedule_after_token(
                token,
                self.name,
                "write_local_result",
                task_id,
                priority=EventPriority.ISSUE,
            )
            return
        self._result_allocations[task_id] = (
            state.core_index,
            base,
            result.size_bytes,
        )
        state.result_local_spans = (MemorySpan(base, result.size_bytes),)
        self._result_local_spans[task_id] = state.result_local_spans
        local_sram = self.rg.cores[state.core_index].local_sram
        requests = [
            (
                local_sram,
                self._new_request(
                    task_id=task_id,
                    stage="local_result_write",
                    address=span.offset_bytes,
                    size_bytes=span.size_bytes,
                    is_write=True,
                ),
            )
            for span in state.result_local_spans
        ]
        self._start_group(
            requests,
            next_kind="local_result_ready",
            task_id=task_id,
            kernel=kernel,
        )

    def _local_result_ready(self, task_id: str, kernel: Any) -> None:
        token = self._local_result_token(task_id)
        if not kernel.token(token).ready:
            kernel.produce_token(token)
        state = self._states[task_id]
        if state.schedule.result.buffer_id is None:
            self._complete_task(task_id, kernel)
            return
        local_sram = self.rg.cores[state.core_index].local_sram
        requests = [
            (
                local_sram,
                self._new_request(
                    task_id=task_id,
                    stage="local_result_read",
                    address=span.offset_bytes,
                    size_bytes=span.size_bytes,
                    is_write=False,
                ),
            )
            for span in state.result_local_spans
        ]
        self._start_group(
            requests,
            next_kind="reserve_global_result",
            task_id=task_id,
            kernel=kernel,
        )

    def _reserve_global_result(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        result = state.schedule.result
        binding = self.bindings[str(result.buffer_id)]
        if binding.offchip_write_space is None:
            kernel.schedule(
                kernel.now_ps,
                self.name,
                "write_global_result",
                task_id,
                priority=EventPriority.DISPATCH,
            )
            return
        requests: list[tuple[Any, RegionAccess]] = []
        for span_index, span in enumerate(
            self._transaction_spans(
                result.spans,
                base_address=binding.base_address,
            )
        ):
            access = RegionAccess(
                access_id=f"{self.name}.{task_id}.output.{span_index}.{self._sequence}",
                tensor_id=binding.buffer.tensor_id or binding.buffer.buffer_id,
                tensor_offset_bytes=span.offset_bytes,
                backing_address=binding.base_address + span.offset_bytes,
                size_bytes=span.size_bytes,
                memory_space=binding.offchip_write_space,
                target="global_sram",
                core_index=state.core_index,
                load_from_offchip=False,
            )
            self._sequence += 1
            state.output_accesses.append(access)
            requests.append((self.residency, access))
        self._start_group(
            requests,
            next_kind="write_global_result",
            task_id=task_id,
            kernel=kernel,
        )

    def _write_global_result(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        result = state.schedule.result
        binding = self.bindings[str(result.buffer_id)]
        dma = self.rg.system_dma_channels[state.core_index]
        if state.output_accesses:
            destinations = tuple(
                (self.residency.physical_address(access), access.size_bytes)
                for access in state.output_accesses
            )
            next_kind = "drain_global_result"
        else:
            destinations = tuple(
                (binding.base_address + span.offset_bytes, span.size_bytes)
                for span in result.spans
            )
            next_kind = "complete_task"
        requests = [
            (
                dma,
                self._new_request(
                    task_id=task_id,
                    stage="global_result_write",
                    address=address,
                    size_bytes=size_bytes,
                    is_write=True,
                ),
            )
            for address, size_bytes in destinations
        ]
        self._start_group(
            requests,
            next_kind=next_kind,
            task_id=task_id,
            kernel=kernel,
        )

    def _drain_global_result(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        dma = self.rg.system_dma_channels[state.core_index]
        requests = [
            (
                dma,
                self._new_request(
                    task_id=task_id,
                    stage="global_result_read",
                    address=self.residency.physical_address(access),
                    size_bytes=access.size_bytes,
                    is_write=False,
                ),
            )
            for access in state.output_accesses
        ]
        self._start_group(
            requests,
            next_kind="write_offchip_result",
            task_id=task_id,
            kernel=kernel,
        )

    def _write_offchip_result(self, task_id: str, kernel: Any) -> None:
        state = self._states[task_id]
        requests: list[tuple[Any, MemoryRequest]] = []
        for access in state.output_accesses:
            self.residency.release(access, kernel, discard=True)
            requests.append(
                (
                    self.memory_router,
                    self._new_request(
                        task_id=task_id,
                        stage="offchip_result_write",
                        address=access.backing_address,
                        size_bytes=access.size_bytes,
                        is_write=True,
                        memory_space=access.memory_space,
                    ),
                )
            )
            self.offchip_write_bytes[access.memory_space] = (
                self.offchip_write_bytes.get(access.memory_space, 0) + access.size_bytes
            )
        state.output_accesses.clear()
        self._start_group(
            requests,
            next_kind="complete_task",
            task_id=task_id,
            kernel=kernel,
        )

    def _complete_task(self, task_id: str, kernel: Any) -> None:
        state = self._states.pop(task_id)
        if not self._streaming:
            kernel.produce_token(self._pipeline_completion_token(task_id))
        self.completed_task_count += 1
        self._completed_tasks.add(task_id)
        self._release_result_if_dead(task_id, kernel)
        self._retire_completed_dependencies(state, kernel)
        if self._streaming and self._completion_remaining_consumers.get(task_id) == 0:
            self._completion_remaining_consumers.pop(task_id, None)
            compute_token = f"{task_id}.done"
            if kernel.token(compute_token).ready:
                kernel.retire_token(compute_token)
        self._available_slots[state.core_index].append(state.slot_index)
        self._fill_core_slots(state.core_index, kernel)
        self._maybe_complete_stream(kernel)

    def _group_member_done(self, group_id: str, kernel: Any) -> None:
        group = self._groups[group_id]
        group.remaining -= 1
        if group.remaining:
            return
        del self._groups[group_id]
        kernel.schedule(
            kernel.now_ps,
            self.name,
            group.next_kind,
            group.task_id,
            priority=EventPriority.DISPATCH,
        )

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind == "retry_request":
            resource, request, group_id = event.payload
            self._issue_or_retry(resource, request, group_id, kernel)
            return
        if event.kind == "group_member_done":
            self._group_member_done(str(event.payload), kernel)
            return
        handlers = {
            "start_task": self._start_task,
            "read_source_operands": self._read_source_operands,
            "stage_local_operands": self._stage_local_operands,
            "wait_for_resident_operands": self._wait_for_resident_operands,
            "read_local_operands": self._read_local_operands,
            "local_operands_ready": self._local_operands_ready,
            "write_register_file": self._write_register_file,
            "issue_compute": self._issue_compute,
            "read_register_file": self._read_register_file,
            "write_local_result": self._write_local_result,
            "local_result_ready": self._local_result_ready,
            "reserve_global_result": self._reserve_global_result,
            "write_global_result": self._write_global_result,
            "drain_global_result": self._drain_global_result,
            "write_offchip_result": self._write_offchip_result,
            "complete_task": self._complete_task,
        }
        try:
            handler = handlers[event.kind]
        except KeyError as error:
            raise ValueError(f"{self.name}: unknown event {event.kind}") from error
        handler(str(event.payload), kernel)

    def snapshot(self) -> dict[str, Any]:
        return {
            "operator": self.operator.op_id,
            "task_generation": "streaming" if self._streaming else "eager",
            "completed_tasks": self.completed_task_count,
            "peak_active_tasks": self.peak_resident_task_count,
            "stream_sources_exhausted": list(self._source_exhausted),
            "local_result_pool": {
                "pool_start": self._result_pool_start,
                "peak_bytes": self.local_result_peak_bytes,
                "capacity_stalls": self.local_result_capacity_stalls,
                "live_allocations": len(self._result_allocations),
            },
            "buffer_bindings": {
                buffer_id: {
                    "tensor_id": binding.buffer.tensor_id,
                    "kind": binding.buffer.kind.value,
                    "base_address": binding.base_address,
                    "size_bytes": binding.buffer.size_bytes,
                }
                for buffer_id, binding in sorted(self.bindings.items())
            },
            "active_tasks": sorted(self._states),
            "pending_tasks_by_core": [len(queue) for queue in self._pending_by_core],
            "available_slots_by_core": [list(slots) for slots in self._available_slots],
            "pending_groups": len(self._groups),
            "offchip_read_bytes": {
                space.value: size for space, size in self.offchip_read_bytes.items()
            },
            "offchip_write_bytes": {
                space.value: size for space, size in self.offchip_write_bytes.items()
            },
        }
