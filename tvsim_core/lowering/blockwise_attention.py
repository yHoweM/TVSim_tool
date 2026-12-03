"""Capacity-bounded blockwise attention task DAGs for tile-event execution.

The schedule keeps score and probability blocks as local producer-consumer
values.  Only Q, K, V, and the final O tensor have off-chip bindings.  This
makes the absence of a materialized ``T x T`` tensor a property of the task
DAG rather than an analytical traffic subtraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from collections.abc import Iterator
from typing import Any

from tvsim_core.lowering.gemm import GemmTile
from tvsim_core.lowering.task_memory import (
    BufferKind,
    MemorySpan,
    OperatorBuffer,
    OperatorTaskMemorySchedule,
    TaskMemorySchedule,
    TaskOperandAccess,
    TaskResultAccess,
)
from tvsim_core.lowering.vector import VectorInstruction
from tvsim_core.lowering.task_stream import LazyStreamView, StreamTask, finalize_task_group
from tvsim_core.memory.interface import MemorySpace, MemoryTransfer, TrafficClass


@dataclass(frozen=True)
class BlockwiseAttentionPlan:
    """Lowered mixed PE/vector schedule for one attention layer."""

    tasks: Any
    task_memory_schedule: OperatorTaskMemorySchedule
    memory_transfers: tuple[MemoryTransfer, ...]
    macs: int
    vector_elements: int
    vector_opcode_counts: dict[str, int]
    q_blocks: int
    kv_blocks: int
    block_working_set_bytes: int
    task_stream: Any | None = None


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
            (
                batch_base
                + (row_start + row) * matrix_columns
                + column_start
            )
            * element_bytes,
            columns * element_bytes,
        )
        for row in range(rows)
    )


def _attention_dimensions(qk_op: Any, softmax_op: Any, pv_op: Any) -> tuple[int, int, int, int]:
    heads = int(qk_op.attrs.get("batch", 1))
    query_tokens = int(qk_op.attrs["m"])
    kv_tokens = int(qk_op.attrs["n"])
    head_dim = int(qk_op.attrs["k"])
    if (
        int(softmax_op.attrs["rows"]) != heads * query_tokens
        or int(softmax_op.attrs["columns"]) != kv_tokens
        or int(pv_op.attrs.get("batch", 1)) != heads
        or int(pv_op.attrs["m"]) != query_tokens
        or int(pv_op.attrs["n"]) != head_dim
        or int(pv_op.attrs["k"]) != kv_tokens
    ):
        raise ValueError("QK, softmax, and PV dimensions do not form one attention layer")
    return heads, query_tokens, kv_tokens, head_dim


def _materialize_blockwise_attention_plan(
    qk_op: Any,
    softmax_op: Any,
    pv_op: Any,
    *,
    runtime_op_id: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    vector_chunk: int,
    q_block_size: int,
    kv_block_size: int,
    attention_element_bytes: int,
    output_element_bytes: int,
    local_sram_capacity_bytes: int,
    _selected_group: tuple[int, int] | None = None,
) -> BlockwiseAttentionPlan:
    """Build an online block-softmax/accumulation DAG.

    A query block is pinned to one core by the scheduler.  Its KV blocks are
    ordered as ``QK -> block softmax/update -> PV accumulation``.  Different
    heads and query blocks remain independent and can execute concurrently.
    """

    if min(
        tile_m,
        tile_n,
        tile_k,
        vector_chunk,
        q_block_size,
        kv_block_size,
        attention_element_bytes,
        output_element_bytes,
        local_sram_capacity_bytes,
    ) <= 0:
        raise ValueError("blockwise attention parameters must be positive")
    heads, query_tokens, kv_tokens, head_dim = _attention_dimensions(
        qk_op, softmax_op, pv_op
    )
    q_block_size = min(q_block_size, tile_m)
    kv_block_size = min(kv_block_size, tile_n)

    largest_q = min(q_block_size, query_tokens)
    largest_kv = min(kv_block_size, kv_tokens)
    block_working_set_bytes = (
        largest_q * head_dim * attention_element_bytes
        + 2 * largest_kv * head_dim * attention_element_bytes
        + 2 * largest_q * largest_kv * attention_element_bytes
        + 2 * largest_q * attention_element_bytes
        + largest_q * head_dim * output_element_bytes
    )
    if block_working_set_bytes > local_sram_capacity_bytes:
        raise ValueError(
            f"{runtime_op_id}: blockwise attention working set "
            f"{block_working_set_bytes} B exceeds local SRAM "
            f"{local_sram_capacity_bytes} B"
        )

    q_bytes = heads * query_tokens * head_dim * attention_element_bytes
    k_bytes = heads * head_dim * kv_tokens * attention_element_bytes
    v_bytes = heads * kv_tokens * head_dim * attention_element_bytes
    o_bytes = heads * query_tokens * head_dim * output_element_bytes
    transfers = (
        MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, q_bytes),
        MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, k_bytes),
        MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, v_bytes),
        MemoryTransfer(
            MemorySpace.LPDDR5,
            TrafficClass.OUTPUT,
            o_bytes,
            is_write=True,
        ),
    )
    buffers = (
        OperatorBuffer(
            "Q",
            BufferKind.ACTIVATION,
            q_bytes,
            0,
            tensor_id=qk_op.inputs[0],
        ),
        OperatorBuffer(
            "K",
            BufferKind.ACTIVATION,
            k_bytes,
            1,
            tensor_id=qk_op.inputs[1],
        ),
        OperatorBuffer(
            "V",
            BufferKind.ACTIVATION,
            v_bytes,
            2,
            tensor_id=pv_op.inputs[1],
        ),
        OperatorBuffer(
            "O",
            BufferKind.OUTPUT,
            o_bytes,
            3,
            tensor_id=pv_op.outputs[0],
        ),
    )

    tasks: list[GemmTile | VectorInstruction] = []
    schedules: list[TaskMemorySchedule] = []
    opcode_counts = {
        "vmax": 0,
        "vfsub": 0,
        "vexp": 0,
        "vsum": 0,
        "vrecip": 0,
        "vfmul": 0,
    }
    q_block_count = ceil(query_tokens / q_block_size)
    kv_block_count = ceil(kv_tokens / kv_block_size)

    head_range = range(heads) if _selected_group is None else (_selected_group[0],)
    for head in head_range:
        q_range = (
            range(0, query_tokens, q_block_size)
            if _selected_group is None
            else (_selected_group[1],)
        )
        for q_start in q_range:
            q_size = min(q_block_size, query_tokens - q_start)
            previous_pv_by_column: dict[int, str] = {}
            previous_norm_id: str | None = None
            previous_block_pv_tokens: tuple[str, ...] = ()

            for kv_start in range(0, kv_tokens, kv_block_size):
                kv_size = min(kv_block_size, kv_tokens - kv_start)
                block_id = f"{runtime_op_id}.h{head}.q{q_start}.kv{kv_start}"
                score_bytes = q_size * kv_size * attention_element_bytes

                qk_fold_count = ceil(head_dim / tile_k)
                previous_qk_id: str | None = None
                for fold_index, k_start in enumerate(range(0, head_dim, tile_k)):
                    k_size = min(tile_k, head_dim - k_start)
                    tile_id = f"{block_id}.qk.k{k_start}"
                    if previous_qk_id is not None:
                        dependencies = (f"{previous_qk_id}.done",)
                    elif previous_block_pv_tokens:
                        dependencies = previous_block_pv_tokens
                    else:
                        dependencies = ()
                    tile = GemmTile(
                        tile_id=tile_id,
                        parent_op=runtime_op_id,
                        m_start=q_start,
                        n_start=kv_start,
                        k_start=k_start,
                        m_size=q_size,
                        n_size=kv_size,
                        k_size=k_size,
                        fold_index=fold_index,
                        fold_count=qk_fold_count,
                        tile_m=tile_m,
                        tile_n=tile_n,
                        depends_on=dependencies,
                        batch_index=head,
                    )
                    operands = [
                        TaskOperandAccess(
                            "Q",
                            _matrix_spans(
                                batch_index=head,
                                matrix_rows=query_tokens,
                                matrix_columns=head_dim,
                                row_start=q_start,
                                column_start=k_start,
                                rows=q_size,
                                columns=k_size,
                                element_bytes=attention_element_bytes,
                            ),
                            buffer_id="Q",
                        ),
                        TaskOperandAccess(
                            "K",
                            _matrix_spans(
                                batch_index=head,
                                matrix_rows=head_dim,
                                matrix_columns=kv_tokens,
                                row_start=k_start,
                                column_start=kv_start,
                                rows=k_size,
                                columns=kv_size,
                                element_bytes=attention_element_bytes,
                            ),
                            buffer_id="K",
                        ),
                    ]
                    if previous_qk_id is not None:
                        operands.append(
                            TaskOperandAccess(
                                "partial_score",
                                (MemorySpan(0, score_bytes),),
                                producer_task_id=previous_qk_id,
                            )
                        )
                    tasks.append(tile)
                    schedules.append(
                        TaskMemorySchedule(
                            tile_id,
                            tuple(operands),
                            TaskResultAccess(f"{block_id}.score", score_bytes),
                        )
                    )
                    previous_qk_id = tile_id

                assert previous_qk_id is not None
                chunk_waves = q_size * ceil(kv_size / vector_chunk)
                score_elements = q_size * kv_size
                row_bytes = q_size * attention_element_bytes

                max_id = f"{block_id}.softmax.block_max"
                block_max = VectorInstruction(
                    max_id,
                    "vmax",
                    score_elements,
                    (f"{block_id}.score",),
                    (f"{block_id}.row_max",),
                    max(1, chunk_waves),
                    1,
                    depends_on=(f"{previous_qk_id}.done",),
                )
                tasks.append(block_max)
                schedules.append(
                    TaskMemorySchedule(
                        max_id,
                        (
                            TaskOperandAccess(
                                f"{block_id}.score",
                                (MemorySpan(0, score_bytes),),
                                producer_task_id=previous_qk_id,
                            ),
                        ),
                        TaskResultAccess(f"{block_id}.row_max", row_bytes),
                    )
                )

                exp_id = f"{block_id}.softmax.exp_sum"
                exp_pack_bytes = score_bytes + row_bytes
                exp_sum = VectorInstruction(
                    exp_id,
                    "vexp",
                    score_elements,
                    (f"{block_id}.score", f"{block_id}.row_max"),
                    (f"{block_id}.exp_sum",),
                    max(1, 3 * chunk_waves),
                    1,
                    depends_on=(block_max.completion_token,),
                )
                tasks.append(exp_sum)
                schedules.append(
                    TaskMemorySchedule(
                        exp_id,
                        (
                            TaskOperandAccess(
                                f"{block_id}.score",
                                (MemorySpan(0, score_bytes),),
                                producer_task_id=previous_qk_id,
                            ),
                            TaskOperandAccess(
                                f"{block_id}.row_max",
                                (MemorySpan(0, row_bytes),),
                                producer_task_id=max_id,
                            ),
                        ),
                        TaskResultAccess(f"{block_id}.exp_sum", exp_pack_bytes),
                    )
                )

                norm_id = f"{block_id}.softmax.normalize_update"
                stats_bytes = 2 * row_bytes
                probability_state_bytes = score_bytes + stats_bytes
                norm_operands = [
                    TaskOperandAccess(
                        f"{block_id}.exp_sum",
                        (MemorySpan(0, exp_pack_bytes),),
                        producer_task_id=exp_id,
                    )
                ]
                norm_dependencies = [exp_sum.completion_token]
                if previous_norm_id is not None:
                    previous_score_bytes = q_size * min(
                        kv_block_size, kv_start
                    ) * attention_element_bytes
                    norm_operands.append(
                        TaskOperandAccess(
                            "running_stats",
                            (MemorySpan(previous_score_bytes, stats_bytes),),
                            producer_task_id=previous_norm_id,
                        )
                    )
                    norm_dependencies.append(f"{previous_norm_id}.done")
                normalize = VectorInstruction(
                    norm_id,
                    "vfmul",
                    score_elements,
                    tuple(operand.value_id for operand in norm_operands),
                    (f"{block_id}.probability_state",),
                    max(1, 2 * chunk_waves + q_size),
                    1,
                    depends_on=tuple(norm_dependencies),
                )
                tasks.append(normalize)
                schedules.append(
                    TaskMemorySchedule(
                        norm_id,
                        tuple(norm_operands),
                        TaskResultAccess(
                            f"{block_id}.probability_state",
                            probability_state_bytes,
                        ),
                    )
                )
                previous_norm_id = norm_id

                opcode_counts["vmax"] += score_elements + q_size
                opcode_counts["vfsub"] += score_elements
                opcode_counts["vexp"] += score_elements
                opcode_counts["vsum"] += score_elements
                opcode_counts["vrecip"] += q_size
                opcode_counts["vfmul"] += score_elements

                rescaled_output_by_column: dict[int, str] = {}
                if previous_pv_by_column:
                    for n_start in range(0, head_dim, tile_n):
                        n_size = min(tile_n, head_dim - n_start)
                        previous_pv_id = previous_pv_by_column[n_start]
                        rescale_id = f"{block_id}.softmax.rescale_o.n{n_start}"
                        output_tile_bytes = q_size * n_size * output_element_bytes
                        rescale_elements = q_size * n_size
                        rescale = VectorInstruction(
                            rescale_id,
                            "vfmul",
                            rescale_elements,
                            ("partial_O", "running_scale"),
                            (f"{block_id}.scaled_O.n{n_start}",),
                            max(1, ceil(rescale_elements / vector_chunk)),
                            1,
                            depends_on=(
                                f"{previous_pv_id}.done",
                                normalize.completion_token,
                            ),
                        )
                        tasks.append(rescale)
                        schedules.append(
                            TaskMemorySchedule(
                                rescale_id,
                                (
                                    TaskOperandAccess(
                                        "partial_O",
                                        (MemorySpan(0, output_tile_bytes),),
                                        producer_task_id=previous_pv_id,
                                    ),
                                    TaskOperandAccess(
                                        "running_scale",
                                        (MemorySpan(score_bytes, stats_bytes),),
                                        producer_task_id=norm_id,
                                    ),
                                ),
                                TaskResultAccess(
                                    f"{block_id}.scaled_O.n{n_start}",
                                    output_tile_bytes,
                                ),
                            )
                        )
                        rescaled_output_by_column[n_start] = rescale_id
                        opcode_counts["vfmul"] += rescale_elements

                current_pv_by_column: dict[int, str] = {}
                for n_start in range(0, head_dim, tile_n):
                    n_size = min(tile_n, head_dim - n_start)
                    pv_fold_count = ceil(kv_size / tile_k)
                    previous_fold_id: str | None = None
                    for fold_index, k_offset in enumerate(range(0, kv_size, tile_k)):
                        k_size = min(tile_k, kv_size - k_offset)
                        tile_id = f"{block_id}.pv.n{n_start}.k{k_offset}"
                        dependency_ids = [norm_id]
                        if previous_fold_id is not None:
                            dependency_ids.append(previous_fold_id)
                        elif n_start in rescaled_output_by_column:
                            dependency_ids.append(rescaled_output_by_column[n_start])
                        tile = GemmTile(
                            tile_id=tile_id,
                            parent_op=runtime_op_id,
                            m_start=q_start,
                            n_start=n_start,
                            k_start=kv_start + k_offset,
                            m_size=q_size,
                            n_size=n_size,
                            k_size=k_size,
                            fold_index=fold_index,
                            fold_count=pv_fold_count,
                            tile_m=tile_m,
                            tile_n=tile_n,
                            depends_on=tuple(f"{item}.done" for item in dependency_ids),
                            batch_index=head,
                        )
                        probability_spans = tuple(
                            MemorySpan(
                                row * kv_size * attention_element_bytes
                                + k_offset * attention_element_bytes,
                                k_size * attention_element_bytes,
                            )
                            for row in range(q_size)
                        )
                        operands = [
                            TaskOperandAccess(
                                "P",
                                probability_spans,
                                producer_task_id=norm_id,
                            ),
                            TaskOperandAccess(
                                "V",
                                _matrix_spans(
                                    batch_index=head,
                                    matrix_rows=kv_tokens,
                                    matrix_columns=head_dim,
                                    row_start=kv_start + k_offset,
                                    column_start=n_start,
                                    rows=k_size,
                                    columns=n_size,
                                    element_bytes=attention_element_bytes,
                                ),
                                buffer_id="V",
                            ),
                        ]
                        prior_output_id = previous_fold_id or rescaled_output_by_column.get(
                            n_start
                        )
                        output_tile_bytes = q_size * n_size * output_element_bytes
                        if prior_output_id is not None:
                            operands.append(
                                TaskOperandAccess(
                                    "partial_O",
                                    (MemorySpan(0, output_tile_bytes),),
                                    producer_task_id=prior_output_id,
                                )
                            )
                        final_output = (
                            kv_start + kv_size == kv_tokens
                            and fold_index + 1 == pv_fold_count
                        )
                        output_spans = (
                            _matrix_spans(
                                batch_index=head,
                                matrix_rows=query_tokens,
                                matrix_columns=head_dim,
                                row_start=q_start,
                                column_start=n_start,
                                rows=q_size,
                                columns=n_size,
                                element_bytes=output_element_bytes,
                            )
                            if final_output
                            else ()
                        )
                        tasks.append(tile)
                        schedules.append(
                            TaskMemorySchedule(
                                tile_id,
                                tuple(operands),
                                TaskResultAccess(
                                    f"{block_id}.O.n{n_start}",
                                    output_tile_bytes,
                                    buffer_id="O" if final_output else None,
                                    spans=output_spans,
                                ),
                            )
                        )
                        previous_fold_id = tile_id
                    assert previous_fold_id is not None
                    current_pv_by_column[n_start] = previous_fold_id

                previous_pv_by_column = current_pv_by_column
                previous_block_pv_tokens = tuple(
                    f"{task_id}.done"
                    for task_id in current_pv_by_column.values()
                )

    macs = sum(task.macs for task in tasks if isinstance(task, GemmTile))
    expected_macs = (
        2 * heads * query_tokens * kv_tokens * head_dim
        if _selected_group is None
        else 2
        * min(q_block_size, query_tokens - _selected_group[1])
        * kv_tokens
        * head_dim
    )
    if macs != expected_macs:
        raise RuntimeError(
            f"{runtime_op_id}: blockwise MAC conservation failed: "
            f"{macs} != {expected_macs}"
        )
    vector_elements = sum(opcode_counts.values())
    return BlockwiseAttentionPlan(
        tasks=tuple(tasks),
        task_memory_schedule=OperatorTaskMemorySchedule(buffers, tuple(schedules)),
        memory_transfers=transfers,
        macs=macs,
        vector_elements=vector_elements,
        vector_opcode_counts=opcode_counts,
        q_blocks=q_block_count,
        kv_blocks=kv_block_count,
        block_working_set_bytes=block_working_set_bytes,
    )


class BlockwiseAttentionTaskStream:
    """Reiterable query-block stream for fused full-event attention."""

    def __init__(
        self,
        qk_op: Any,
        softmax_op: Any,
        pv_op: Any,
        **parameters: Any,
    ) -> None:
        self.qk_op = qk_op
        self.softmax_op = softmax_op
        self.pv_op = pv_op
        self.parameters = dict(parameters)
        self.heads, self.query_tokens, self.kv_tokens, self.head_dim = (
            _attention_dimensions(qk_op, softmax_op, pv_op)
        )
        self.q_block_size = min(
            int(parameters["q_block_size"]), int(parameters["tile_m"])
        )
        self.kv_block_size = min(
            int(parameters["kv_block_size"]), int(parameters["tile_n"])
        )
        self.q_blocks = ceil(self.query_tokens / self.q_block_size)
        self.kv_blocks = ceil(self.kv_tokens / self.kv_block_size)
        self.group_count = self.heads * self.q_blocks

        sample = _materialize_blockwise_attention_plan(
            qk_op,
            softmax_op,
            pv_op,
            **self.parameters,
            _selected_group=(0, 0),
        )
        self.buffers = sample.task_memory_schedule.buffers
        self.memory_transfers = sample.memory_transfers
        self.block_working_set_bytes = sample.block_working_set_bytes
        self.max_external_input_bytes = max(
            sum(
                operand.size_bytes
                for operand in schedule.operands
                if operand.buffer_id is not None
            )
            for schedule in sample.task_memory_schedule.tasks
        )
        self.max_result_bytes = max(
            schedule.result.size_bytes for schedule in sample.task_memory_schedule.tasks
        )

        tile_k = int(parameters["tile_k"])
        tile_n = int(parameters["tile_n"])
        output_columns = ceil(self.head_dim / tile_n)
        tasks_per_query_block = 0
        for kv_start in range(0, self.kv_tokens, self.kv_block_size):
            kv_size = min(self.kv_block_size, self.kv_tokens - kv_start)
            tasks_per_query_block += ceil(self.head_dim / tile_k) + 3
            if kv_start:
                tasks_per_query_block += output_columns
            tasks_per_query_block += output_columns * ceil(kv_size / tile_k)
        self.task_count = self.group_count * tasks_per_query_block
        self.max_group_task_count = tasks_per_query_block

        score_elements = self.heads * self.query_tokens * self.kv_tokens
        row_block_elements = self.heads * self.query_tokens * self.kv_blocks
        rescale_elements = (
            self.heads
            * self.query_tokens
            * self.head_dim
            * max(0, self.kv_blocks - 1)
        )
        self.vector_opcode_counts = {
            "vmax": score_elements + row_block_elements,
            "vfsub": score_elements,
            "vexp": score_elements,
            "vsum": score_elements,
            "vrecip": row_block_elements,
            "vfmul": score_elements + rescale_elements,
        }
        self.vector_elements = sum(self.vector_opcode_counts.values())
        self.macs = (
            2
            * self.heads
            * self.query_tokens
            * self.kv_tokens
            * self.head_dim
        )

    @property
    def tasks(self) -> LazyStreamView[GemmTile | VectorInstruction]:
        return LazyStreamView(self, "task")

    @property
    def schedules(self) -> LazyStreamView[TaskMemorySchedule]:
        return LazyStreamView(self, "schedule")

    def iter_group(self, group_index: int) -> Iterator[StreamTask]:
        if not 0 <= group_index < self.group_count:
            raise IndexError(group_index)
        head, q_block = divmod(group_index, self.q_blocks)
        q_start = q_block * self.q_block_size
        materialized = _materialize_blockwise_attention_plan(
            self.qk_op,
            self.softmax_op,
            self.pv_op,
            **self.parameters,
            _selected_group=(head, q_start),
        )
        pairs = tuple(
            zip(materialized.tasks, materialized.task_memory_schedule.tasks)
        )
        yield from finalize_task_group(pairs)

    def iter_all(self) -> Iterator[StreamTask]:
        for group_index in range(self.group_count):
            yield from self.iter_group(group_index)


def build_blockwise_attention_plan(
    qk_op: Any,
    softmax_op: Any,
    pv_op: Any,
    *,
    runtime_op_id: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    vector_chunk: int,
    q_block_size: int,
    kv_block_size: int,
    attention_element_bytes: int,
    output_element_bytes: int,
    local_sram_capacity_bytes: int,
) -> BlockwiseAttentionPlan:
    """Build a lazy full-event plan without materializing all query blocks."""

    parameters = {
        "runtime_op_id": runtime_op_id,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "vector_chunk": vector_chunk,
        "q_block_size": q_block_size,
        "kv_block_size": kv_block_size,
        "attention_element_bytes": attention_element_bytes,
        "output_element_bytes": output_element_bytes,
        "local_sram_capacity_bytes": local_sram_capacity_bytes,
    }
    source = BlockwiseAttentionTaskStream(
        qk_op,
        softmax_op,
        pv_op,
        **parameters,
    )
    return BlockwiseAttentionPlan(
        tasks=source.tasks,
        task_memory_schedule=OperatorTaskMemorySchedule(
            source.buffers, source.schedules
        ),
        memory_transfers=source.memory_transfers,
        macs=source.macs,
        vector_elements=source.vector_elements,
        vector_opcode_counts=source.vector_opcode_counts,
        q_blocks=source.q_blocks,
        kv_blocks=source.kv_blocks,
        block_working_set_bytes=source.block_working_set_bytes,
        task_stream=source,
    )
