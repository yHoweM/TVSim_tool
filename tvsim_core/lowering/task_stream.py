"""Reiterable, group-partitioned task streams for full-event execution.

The stream keeps one dependency-connected task group resident at a time.  A
group is an output tile for GEMM, one vector chunk, or one attention query
block.  This preserves every hardware event while avoiding an eager Python
object graph proportional to the complete workload.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from math import ceil
from typing import Any, Generic, Protocol, TypeVar

from tvsim_core.lowering.gemm import GemmTile
from tvsim_core.lowering.task_memory import (
    OperatorBuffer,
    TaskMemorySchedule,
    build_gemm_task_memory_schedule,
    build_vector_task_memory_schedule,
)
from tvsim_core.lowering.vector import VectorInstruction


TaskT = TypeVar("TaskT")


@dataclass(frozen=True, slots=True)
class StreamTask:
    """One task plus exact lifetimes for its two completion-visible values."""

    task: GemmTile | VectorInstruction
    schedule: TaskMemorySchedule
    result_consumer_count: int
    completion_consumer_count: int


class TaskStreamSource(Protocol):
    """A finite task sequence partitioned into independent scheduling groups."""

    buffers: tuple[OperatorBuffer, ...]
    group_count: int
    task_count: int
    max_external_input_bytes: int
    max_result_bytes: int
    max_group_task_count: int

    def iter_group(self, group_index: int) -> Iterator[StreamTask]: ...

    def iter_all(self) -> Iterator[StreamTask]: ...


def finalize_task_group(
    pairs: Sequence[tuple[GemmTile | VectorInstruction, TaskMemorySchedule]],
) -> tuple[StreamTask, ...]:
    """Attach exact result and compute-token consumer counts to one group."""

    task_ids = {
        (getattr(task, "tile_id", None) or task.instruction_id) for task, _ in pairs
    }
    result_consumers = {task_id: 0 for task_id in task_ids}
    completion_consumers = {task_id: 0 for task_id in task_ids}
    for task, schedule in pairs:
        local_producers = {
            str(operand.producer_task_id)
            for operand in schedule.operands
            if operand.producer_task_id is not None
        }
        for producer in local_producers:
            if producer not in task_ids:
                raise ValueError(
                    f"{schedule.task_id}: local producer {producer} crosses a stream group"
                )
            result_consumers[producer] += 1

        compute_producers = set(local_producers)
        for token in getattr(task, "depends_on", ()):
            if token.endswith(".done") and token[:-5] in task_ids:
                compute_producers.add(token[:-5])
        for producer in compute_producers:
            completion_consumers[producer] += 1

    return tuple(
        StreamTask(
            task,
            schedule,
            result_consumers[schedule.task_id],
            completion_consumers[schedule.task_id],
        )
        for task, schedule in pairs
    )


class LazyStreamView(Sequence[TaskT], Generic[TaskT]):
    """Compatibility sequence projected from a reiterable task source."""

    def __init__(self, source: TaskStreamSource, attribute: str) -> None:
        self._source = source
        self._attribute = attribute

    def __len__(self) -> int:
        return self._source.task_count

    def __iter__(self) -> Iterator[TaskT]:
        for item in self._source.iter_all():
            yield getattr(item, self._attribute)

    def __getitem__(self, index: int | slice) -> TaskT | tuple[TaskT, ...]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                return tuple(islice(iter(self), start, stop))
            return tuple(self)[index]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        try:
            return next(islice(iter(self), index, index + 1))
        except StopIteration as error:
            raise IndexError(index) from error


class _BaseTaskStream:
    def iter_all(self) -> Iterator[StreamTask]:
        for group_index in range(self.group_count):
            yield from self.iter_group(group_index)

    @property
    def tasks(self) -> LazyStreamView[GemmTile | VectorInstruction]:
        return LazyStreamView(self, "task")

    @property
    def schedules(self) -> LazyStreamView[TaskMemorySchedule]:
        return LazyStreamView(self, "schedule")


class GemmTaskStream(_BaseTaskStream):
    """Lazy output-stationary GEMM folds grouped by output rectangle."""

    def __init__(
        self,
        op: Any,
        *,
        runtime_op_id: str,
        tile_m: int,
        tile_n: int,
        tile_k: int,
        output_element_bytes: int,
        gemm_element_bytes: int,
        static_weight_element_bytes: int,
        attention_element_bytes: int,
        attention_mode: str,
    ) -> None:
        self.op = op
        self.runtime_op_id = runtime_op_id
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.tile_k = tile_k
        self.output_element_bytes = output_element_bytes
        self.gemm_element_bytes = gemm_element_bytes
        self.static_weight_element_bytes = static_weight_element_bytes
        self.attention_element_bytes = attention_element_bytes
        self.attention_mode = attention_mode
        self.m = int(op.attrs["m"])
        self.n = int(op.attrs["n"])
        self.k = int(op.attrs["k"])
        self.batch = int(op.attrs.get("batch", 1))
        self.m_tiles = ceil(self.m / tile_m)
        self.n_tiles = ceil(self.n / tile_n)
        self.fold_count = ceil(self.k / tile_k)
        self.group_count = self.batch * self.m_tiles * self.n_tiles
        self.task_count = self.group_count * self.fold_count
        self.max_group_task_count = self.fold_count
        empty = build_gemm_task_memory_schedule(
            op,
            (),
            output_element_bytes=output_element_bytes,
            gemm_element_bytes=gemm_element_bytes,
            static_weight_element_bytes=static_weight_element_bytes,
            attention_element_bytes=attention_element_bytes,
            attention_mode=attention_mode,
        )
        self.buffers = empty.buffers
        sample = tuple(self.iter_group(0))
        self.max_external_input_bytes = max(
            sum(
                operand.size_bytes
                for operand in item.schedule.operands
                if operand.buffer_id is not None
            )
            for item in sample
        )
        self.max_result_bytes = max(item.schedule.result.size_bytes for item in sample)

    def _group_coordinates(self, group_index: int) -> tuple[int, int, int]:
        if not 0 <= group_index < self.group_count:
            raise IndexError(group_index)
        groups_per_batch = self.m_tiles * self.n_tiles
        batch_index, within_batch = divmod(group_index, groups_per_batch)
        m_index, n_index = divmod(within_batch, self.n_tiles)
        return batch_index, m_index * self.tile_m, n_index * self.tile_n

    def iter_group(self, group_index: int) -> Iterator[StreamTask]:
        batch_index, m_start, n_start = self._group_coordinates(group_index)
        m_size = min(self.tile_m, self.m - m_start)
        n_size = min(self.tile_n, self.n - n_start)
        tiled_id = (
            self.runtime_op_id
            if self.batch == 1
            else f"{self.runtime_op_id}.h{batch_index}"
        )
        tasks: list[GemmTile] = []
        previous_token: str | None = None
        for fold_index, k_start in enumerate(range(0, self.k, self.tile_k)):
            tile_id = f"{tiled_id}.m{m_start}.n{n_start}.k{k_start}"
            tile = GemmTile(
                tile_id=tile_id,
                parent_op=self.runtime_op_id,
                m_start=m_start,
                n_start=n_start,
                k_start=k_start,
                m_size=m_size,
                n_size=n_size,
                k_size=min(self.tile_k, self.k - k_start),
                fold_index=fold_index,
                fold_count=self.fold_count,
                tile_m=self.tile_m,
                tile_n=self.tile_n,
                depends_on=(() if previous_token is None else (previous_token,)),
                batch_index=batch_index,
            )
            tasks.append(tile)
            previous_token = tile.completion_token
        schedule = build_gemm_task_memory_schedule(
            self.op,
            tasks,
            output_element_bytes=self.output_element_bytes,
            gemm_element_bytes=self.gemm_element_bytes,
            static_weight_element_bytes=self.static_weight_element_bytes,
            attention_element_bytes=self.attention_element_bytes,
            attention_mode=self.attention_mode,
        )
        yield from finalize_task_group(tuple(zip(tasks, schedule.tasks)))


class VectorTaskStream(_BaseTaskStream):
    """Lazy element-wise vector chunks with each independent chunk as a group."""

    def __init__(
        self,
        op: Any,
        *,
        runtime_op_id: str,
        chunk_size: int,
        element_bytes: int,
        attention_mode: str,
    ) -> None:
        if op.kind == "softmax":
            raise ValueError("row-wise softmax requires its dedicated lowering")
        self.op = op
        self.runtime_op_id = runtime_op_id
        self.chunk_size = chunk_size
        self.element_bytes = element_bytes
        self.attention_mode = attention_mode
        self.elements = int(op.attrs["elements"])
        self.operation = str(op.attrs["operation"])
        self.input_count = int(op.attrs.get("input_count", 1))
        self.group_count = ceil(self.elements / chunk_size)
        self.task_count = self.group_count
        self.max_group_task_count = 1
        empty = build_vector_task_memory_schedule(
            op,
            runtime_op_id,
            (),
            element_bytes=element_bytes,
            attention_mode=attention_mode,
        )
        self.buffers = empty.buffers
        self.max_external_input_bytes = (
            min(chunk_size, self.elements) * element_bytes * self.input_count
        )
        self.max_result_bytes = min(chunk_size, self.elements) * element_bytes

    def iter_group(self, group_index: int) -> Iterator[StreamTask]:
        if not 0 <= group_index < self.group_count:
            raise IndexError(group_index)
        start = group_index * self.chunk_size
        elements = min(self.chunk_size, self.elements - start)
        sources = tuple(
            f"{register}.c{group_index}"
            for register in (
                f"{self.runtime_op_id}.input",
                *(
                    f"{self.runtime_op_id}.input{index}"
                    for index in range(1, self.input_count)
                ),
            )
        )
        instruction = VectorInstruction(
            instruction_id=f"{self.runtime_op_id}.c{group_index}.0.{self.operation}",
            opcode=self.operation,
            elements=elements,
            reads=sources,
            writes=(f"{self.runtime_op_id}.output.c{group_index}",),
            latency_cycles=1,
            ii_cycles=1,
            chunk_index=group_index,
            element_offset=start,
        )
        schedule = build_vector_task_memory_schedule(
            self.op,
            self.runtime_op_id,
            (instruction,),
            element_bytes=self.element_bytes,
            attention_mode=self.attention_mode,
        )
        yield from finalize_task_group(((instruction, schedule.tasks[0]),))


@dataclass(frozen=True)
class StreamingAssignment:
    """Online round-robin assignment without a per-task mapping."""

    source: TaskStreamSource
    num_cores: int
    first_group: int
    serial: bool = False

    def iter_core(self, core_index: int) -> Iterator[StreamTask]:
        if not 0 <= core_index < self.num_cores:
            raise IndexError(core_index)
        if self.serial:
            if core_index != 0:
                return
            for group_index in range(self.source.group_count):
                yield from self.source.iter_group(group_index)
            return
        first_core = self.first_group % self.num_cores
        first_local_group = (core_index - first_core) % self.num_cores
        for group_index in range(
            first_local_group, self.source.group_count, self.num_cores
        ):
            yield from self.source.iter_group(group_index)
