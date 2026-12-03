"""Explicit on-chip data-movement schedules for lowered compute tasks.

The semantic ``MemoryTransfer`` list describes traffic at an operator boundary.
This module complements it with the strided tensor regions consumed and produced
by every GEMM tile or vector instruction.  Dispatchers can therefore time real
Global-SRAM, local-SRAM, and register-file requests without reconstructing
tensor geometry from task identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from collections.abc import Sequence
from typing import Any, Iterable

from tvsim_core.lowering.gemm import GemmTile
from tvsim_core.lowering.vector import VectorInstruction


class BufferKind(str, Enum):
    ACTIVATION = "activation"
    STATIC_WEIGHT = "static_weight"
    OUTPUT = "output"
    LOCAL_VALUE = "local_value"


@dataclass(frozen=True, slots=True)
class MemorySpan:
    """One contiguous byte range relative to an operator buffer."""

    offset_bytes: int
    size_bytes: int

    def __post_init__(self) -> None:
        if self.offset_bytes < 0 or self.size_bytes <= 0:
            raise ValueError("memory spans require a non-negative offset and positive size")


@dataclass(frozen=True, slots=True)
class OperatorBuffer:
    """A logical tensor buffer and its optional semantic transfer binding."""

    buffer_id: str
    kind: BufferKind
    size_bytes: int
    semantic_transfer_index: int | None
    semantic_offset_bytes: int = 0
    tensor_id: str | None = None

    def __post_init__(self) -> None:
        if not self.buffer_id or self.size_bytes <= 0 or self.semantic_offset_bytes < 0:
            raise ValueError("operator buffers require an id, positive size, and valid offset")


@dataclass(frozen=True, slots=True)
class TaskOperandAccess:
    """Task input fetched from an operator buffer or a prior local result."""

    value_id: str
    spans: tuple[MemorySpan, ...]
    buffer_id: str | None = None
    producer_task_id: str | None = None

    def __post_init__(self) -> None:
        if not self.value_id or not self.spans:
            raise ValueError("task operands require an id and at least one span")
        if (self.buffer_id is None) == (self.producer_task_id is None):
            raise ValueError("task operands require exactly one storage source")

    @property
    def size_bytes(self) -> int:
        return sum(span.size_bytes for span in self.spans)


@dataclass(frozen=True, slots=True)
class TaskResultAccess:
    """Task output written locally and, when bound, into an operator buffer."""

    value_id: str
    size_bytes: int
    buffer_id: str | None = None
    spans: tuple[MemorySpan, ...] = ()

    def __post_init__(self) -> None:
        if not self.value_id or self.size_bytes <= 0:
            raise ValueError("task results require an id and positive size")
        if (self.buffer_id is None) != (not self.spans):
            raise ValueError("global task results require both a buffer and spans")
        if self.spans and sum(span.size_bytes for span in self.spans) != self.size_bytes:
            raise ValueError("result spans must cover the complete result")


@dataclass(frozen=True, slots=True)
class TaskMemorySchedule:
    task_id: str
    operands: tuple[TaskOperandAccess, ...]
    result: TaskResultAccess

    @property
    def input_bytes(self) -> int:
        return sum(operand.size_bytes for operand in self.operands)


@dataclass(frozen=True, slots=True)
class OperatorTaskMemorySchedule:
    buffers: tuple[OperatorBuffer, ...]
    tasks: Sequence[TaskMemorySchedule]

    def buffer_map(self) -> dict[str, OperatorBuffer]:
        return {buffer.buffer_id: buffer for buffer in self.buffers}

    def task_map(self) -> dict[str, TaskMemorySchedule]:
        return {task.task_id: task for task in self.tasks}


def _matrix_spans(
    *,
    batch_index: int,
    matrix_rows: int,
    matrix_columns: int,
    row_start: int,
    column_start: int,
    rows: int,
    columns: int,
    element_bytes: int,
) -> tuple[MemorySpan, ...]:
    batch_base = batch_index * matrix_rows * matrix_columns
    return tuple(
        MemorySpan(
            (batch_base + (row_start + row) * matrix_columns + column_start)
            * element_bytes,
            columns * element_bytes,
        )
        for row in range(rows)
    )


def _task_id(task: GemmTile | VectorInstruction) -> str:
    return getattr(task, "tile_id", None) or task.instruction_id


def build_gemm_task_memory_schedule(
    op: Any,
    tasks: Iterable[GemmTile],
    *,
    output_element_bytes: int,
    gemm_element_bytes: int,
    static_weight_element_bytes: int,
    attention_element_bytes: int,
    attention_mode: str,
) -> OperatorTaskMemorySchedule:
    """Build exact row-strided A/B/C regions for every GEMM K fold."""

    task_tuple = tuple(tasks)
    m, n, k = (int(op.attrs[key]) for key in ("m", "n", "k"))
    batch = int(op.attrs.get("batch", 1))
    role = op.attrs.get("attention_role")
    operand_bytes = attention_element_bytes if role else gemm_element_bytes
    weight_bytes = static_weight_element_bytes if len(op.inputs) == 1 else operand_bytes
    is_static_weight = len(op.inputs) == 1
    fused = attention_mode in {"fused_tiled", "fused_tiled_capacity"}

    # Semantic transfer ordering is defined by _gemm_memory_transfers.
    if fused and role == "pv":
        a_transfer = None
        b_transfer = 0
        c_transfer = 1
    else:
        a_transfer = 0
        b_transfer = 1
        c_transfer = None if fused and role == "qk" else 2

    buffers = (
        OperatorBuffer(
            "A",
            BufferKind.ACTIVATION,
            batch * m * k * operand_bytes,
            a_transfer,
            tensor_id=op.inputs[0],
        ),
        OperatorBuffer(
            "B",
            BufferKind.STATIC_WEIGHT if is_static_weight else BufferKind.ACTIVATION,
            (1 if is_static_weight else batch) * k * n * weight_bytes,
            b_transfer,
            tensor_id=(f"{op.op_id}.static_weight" if is_static_weight else op.inputs[1]),
        ),
        OperatorBuffer(
            "C",
            BufferKind.OUTPUT,
            batch * m * n * output_element_bytes,
            c_transfer,
            tensor_id=op.outputs[0],
        ),
    )
    schedules: list[TaskMemorySchedule] = []
    for tile in task_tuple:
        a_spans = _matrix_spans(
            batch_index=tile.batch_index,
            matrix_rows=m,
            matrix_columns=k,
            row_start=tile.m_start,
            column_start=tile.k_start,
            rows=tile.m_size,
            columns=tile.k_size,
            element_bytes=operand_bytes,
        )
        b_spans = _matrix_spans(
            batch_index=0 if is_static_weight else tile.batch_index,
            matrix_rows=k,
            matrix_columns=n,
            row_start=tile.k_start,
            column_start=tile.n_start,
            rows=tile.k_size,
            columns=tile.n_size,
            element_bytes=weight_bytes,
        )
        c_spans = _matrix_spans(
            batch_index=tile.batch_index,
            matrix_rows=m,
            matrix_columns=n,
            row_start=tile.m_start,
            column_start=tile.n_start,
            rows=tile.m_size,
            columns=tile.n_size,
            element_bytes=output_element_bytes,
        )
        operands = [
            TaskOperandAccess("A", a_spans, buffer_id="A"),
            TaskOperandAccess("B", b_spans, buffer_id="B"),
        ]
        if tile.fold_index:
            producer_token = tile.depends_on[0]
            producer_task = producer_token[: -len(".done")]
            partial_bytes = sum(span.size_bytes for span in c_spans)
            operands.append(
                TaskOperandAccess(
                    "partial_C",
                    (MemorySpan(0, partial_bytes),),
                    producer_task_id=producer_task,
                )
            )
        result_bytes = sum(span.size_bytes for span in c_spans)
        schedules.append(
            TaskMemorySchedule(
                tile.tile_id,
                tuple(operands),
                TaskResultAccess(
                    "C",
                    result_bytes,
                    buffer_id="C" if tile.is_final_fold else None,
                    spans=c_spans if tile.is_final_fold else (),
                ),
            )
        )
    return OperatorTaskMemorySchedule(buffers, tuple(schedules))


def _external_input_index(register: str, op_id: str, input_count: int) -> int | None:
    # Check numbered inputs first because ``input1`` also starts with ``input``.
    for index in range(input_count - 1, 0, -1):
        prefix = f"{op_id}.input{index}"
        if register == prefix or register.startswith(f"{prefix}."):
            return index
    prefix = f"{op_id}.input"
    if register == prefix or register.startswith(f"{prefix}."):
        return 0
    return None


def build_vector_task_memory_schedule(
    op: Any,
    runtime_op_id: str,
    tasks: Iterable[VectorInstruction],
    *,
    element_bytes: int,
    attention_mode: str,
) -> OperatorTaskMemorySchedule:
    """Build vector chunk accesses while retaining local intermediate values."""

    task_tuple = tuple(tasks)
    output_elements = (
        int(op.attrs["rows"]) * int(op.attrs["columns"])
        if op.kind == "softmax"
        else int(op.attrs["elements"])
    )
    input_count = int(op.attrs.get("input_count", 1))
    fused_softmax = (
        attention_mode in {"fused_tiled", "fused_tiled_capacity"}
        and op.attrs.get("attention_role") == "softmax"
    )
    buffers = [
        OperatorBuffer(
            f"input{index}",
            BufferKind.ACTIVATION,
            output_elements * element_bytes,
            None if fused_softmax else 0,
            semantic_offset_bytes=index * output_elements * element_bytes,
            tensor_id=op.inputs[index],
        )
        for index in range(input_count)
    ]
    buffers.append(
        OperatorBuffer(
            "output",
            BufferKind.OUTPUT,
            output_elements * element_bytes,
            None if fused_softmax else (0 if fused_softmax else 1),
            tensor_id=op.outputs[0],
        )
    )

    producer_by_value = {
        value: instruction.instruction_id
        for instruction in task_tuple
        for value in instruction.writes
    }
    consumed_values = {value for instruction in task_tuple for value in instruction.reads}
    schedules: list[TaskMemorySchedule] = []
    for instruction in task_tuple:
        operands: list[TaskOperandAccess] = []
        bytes_per_value = instruction.elements * element_bytes
        for value in instruction.reads:
            producer = producer_by_value.get(value)
            if producer is not None:
                operands.append(
                    TaskOperandAccess(
                        value,
                        (MemorySpan(0, bytes_per_value),),
                        producer_task_id=producer,
                    )
                )
                continue
            input_index = _external_input_index(value, runtime_op_id, input_count)
            if input_index is None:
                raise ValueError(
                    f"{instruction.instruction_id}: no producer or operator input for {value}"
                )
            operands.append(
                TaskOperandAccess(
                    value,
                    (MemorySpan(instruction.element_offset * element_bytes, bytes_per_value),),
                    buffer_id=f"input{input_index}",
                )
            )

        external_writes = tuple(value for value in instruction.writes if value not in consumed_values)
        result_bytes = instruction.elements * len(instruction.writes) * element_bytes
        write_global = bool(external_writes)
        result_spans = (
            (MemorySpan(instruction.element_offset * element_bytes, result_bytes),)
            if write_global
            else ()
        )
        schedules.append(
            TaskMemorySchedule(
                instruction.instruction_id,
                tuple(operands),
                TaskResultAccess(
                    instruction.writes[0],
                    result_bytes,
                    buffer_id="output" if write_global else None,
                    spans=result_spans,
                ),
            )
        )
    return OperatorTaskMemorySchedule(tuple(buffers), tuple(schedules))
