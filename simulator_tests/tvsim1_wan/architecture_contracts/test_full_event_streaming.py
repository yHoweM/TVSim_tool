"""Equivalence and bounded-materialization contracts for full-event streams."""

from __future__ import annotations

from dataclasses import replace

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import DiTDispatcher, _RunAccumulator, _TraceMarker
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.inputs import load_ai_workload_config, load_hardware_config
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.ir_generator.wan import build_wan_block
from tvsim_core.lowering.dit_block import (
    LoweredDiTBlock,
    LoweringConfig,
    lower_dit_block,
)
from tvsim_core.lowering.gemm import GemmOp, lower_gemm
from tvsim_core.lowering.task_memory import (
    OperatorTaskMemorySchedule,
    build_gemm_task_memory_schedule,
    build_vector_task_memory_schedule,
)
from tvsim_core.lowering.vector import VectorOp, lower_vector
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.router import MemoryRouter

from simulator_tests.tvsim1_wan.architecture_contracts.test_blockwise_attention_events import (
    _attention_workload,
    _lowering as _attention_lowering,
)
from tvsim_core.lowering.blockwise_attention import (
    _materialize_blockwise_attention_plan,
)


def _gemm_workload(m: int = 8, n: int = 8, k: int = 8) -> WorkloadIR:
    return WorkloadIR(
        "1.0",
        (
            TensorIR("a", (m, k), "int8"),
            TensorIR("b", (k, n), "int8"),
            TensorIR("c", (m, n), "int8", producer="gemm"),
        ),
        (
            OpIR(
                "gemm",
                "gemm",
                ("a", "b"),
                ("c",),
                attrs={"m": m, "n": n, "k": k},
            ),
        ),
        {"dtype": "int8", "block_index": 0},
    )


def _tile_lowering() -> LoweringConfig:
    return LoweringConfig(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=4,
        element_bytes=1,
        memory_timing_mode="tile_events",
        tile_buffer_slots=2,
    )


def _run_lowered(block: LoweredDiTBlock, *, global_sram_bytes: int = 1 << 20):
    config = ResourceGraphConfig(
        num_cores=2,
        pe_rows=4,
        pe_cols=4,
        cycle_ps=1_000,
        dtype="int8",
        sram_capacity_bytes=global_sram_bytes,
        sram_num_banks=4,
        sram_latency_ps=500,
        sram_bank_queue_depth=64,
        sram_interleave_bytes=4,
        local_sram_capacity_bytes=1 << 16,
        local_sram_num_banks=4,
        local_sram_latency_ps=500,
        local_sram_bank_queue_depth=64,
        local_sram_interleave_bytes=4,
        system_dma_burst_bytes=4,
        system_dma_max_outstanding=8,
        system_dma_queue_depth=32,
        dma_burst_bytes=4,
        dma_max_outstanding=8,
        dma_queue_depth=32,
        noc_credits=16,
    )
    graph = ResourceGraph(config)
    router = MemoryRouter(
        create_memory_backends(fixed_latency_ps=10, max_outstanding=128)
    )
    dispatcher = DiTDispatcher(
        (_gemm_workload(),),
        _tile_lowering(),
        config.cycle_ps,
        router,
        resource_graph=graph,
        scheduler=RoundRobinScheduler(graph.num_cores),
        trace_enabled=True,
    )
    kernel = EventKernel(trace_enabled=True)
    router.register_backends(kernel)
    graph.register(kernel)
    marker = _TraceMarker()
    kernel.register(marker)
    accumulator = _RunAccumulator()
    dispatcher._simulate_block_tile_events(
        block,
        0,
        0,
        accumulator,
        "s0.b0.",
        kernel,
        False,
        marker,
    )
    return accumulator, kernel


def test_gemm_stream_reproduces_eager_tasks_and_memory_schedules() -> None:
    workload = _gemm_workload()
    operator = lower_dit_block(workload, _tile_lowering()).operators[0]
    eager_tasks = lower_gemm(GemmOp("gemm", 8, 8, 8, 4, 4, 4))
    eager_schedule = build_gemm_task_memory_schedule(
        workload.ops[0],
        eager_tasks,
        output_element_bytes=1,
        gemm_element_bytes=1,
        static_weight_element_bytes=1,
        attention_element_bytes=1,
        attention_mode="materialized",
    )
    assert tuple(operator.tasks) == eager_tasks
    assert tuple(operator.task_memory_schedule.tasks) == eager_schedule.tasks


def test_vector_stream_reproduces_eager_chunks_and_memory_schedules() -> None:
    workload = WorkloadIR(
        "1.0",
        (
            TensorIR("x", (10,), "int8"),
            TensorIR("y", (10,), "int8", producer="add"),
        ),
        (
            OpIR(
                "add",
                "vector",
                ("x",),
                ("y",),
                attrs={"operation": "vadd", "elements": 10, "input_count": 1},
            ),
        ),
        {"dtype": "int8", "block_index": 0},
    )
    operator = lower_dit_block(workload, _tile_lowering()).operators[0]
    vector_op = VectorOp(
        "add",
        10,
        4,
        ("vadd",),
        input_register="add.input",
        output_register="add.output",
    )
    eager_tasks = lower_vector(vector_op)
    eager_schedule = build_vector_task_memory_schedule(
        workload.ops[0],
        "add",
        eager_tasks,
        element_bytes=1,
        attention_mode="materialized",
    )
    assert tuple(operator.tasks) == eager_tasks
    assert tuple(operator.task_memory_schedule.tasks) == eager_schedule.tasks


def test_attention_stream_reproduces_complete_eager_query_dag() -> None:
    workload = _attention_workload()
    config = _attention_lowering()
    streamed = lower_dit_block(workload, config).operators[0]
    qk, softmax, pv = workload.ops
    eager = _materialize_blockwise_attention_plan(
        qk,
        softmax,
        pv,
        runtime_op_id="pv",
        tile_m=config.tile_m,
        tile_n=config.tile_n,
        tile_k=config.tile_k,
        vector_chunk=config.vector_chunk,
        q_block_size=config.q_block_size,
        kv_block_size=config.kv_block_size,
        attention_element_bytes=config.attention_element_bytes,
        output_element_bytes=config.element_bytes,
        local_sram_capacity_bytes=config.local_sram_capacity_bytes,
    )
    assert tuple(streamed.tasks) == eager.tasks
    assert tuple(streamed.task_memory_schedule.tasks) == eager.task_memory_schedule.tasks
    assert streamed.macs == eager.macs
    assert streamed.vector_opcode_counts == eager.vector_opcode_counts


def test_streaming_and_eager_executor_are_event_exact() -> None:
    streamed_block = lower_dit_block(_gemm_workload(), _tile_lowering())
    streamed_operator = streamed_block.operators[0]
    eager_operator = replace(
        streamed_operator,
        tasks=tuple(streamed_operator.tasks),
        task_memory_schedule=OperatorTaskMemorySchedule(
            streamed_operator.task_memory_schedule.buffers,
            tuple(streamed_operator.task_memory_schedule.tasks),
        ),
        task_stream=None,
    )
    eager_block = replace(streamed_block, operators=(eager_operator,))

    streamed, streamed_kernel = _run_lowered(streamed_block)
    eager, eager_kernel = _run_lowered(eager_block)
    assert streamed.now_ps == eager.now_ps
    assert streamed.gemm_macs == eager.gemm_macs
    assert streamed.memory_bytes_by_space == eager.memory_bytes_by_space
    assert streamed.local_sram_read_bytes == eager.local_sram_read_bytes
    assert streamed.local_sram_write_bytes == eager.local_sram_write_bytes
    assert streamed.rf_read_bytes == eager.rf_read_bytes
    assert streamed.rf_write_bytes == eager.rf_write_bytes
    assert streamed.per_core_pe_busy_ps == eager.per_core_pe_busy_ps
    assert streamed.per_core_vector_busy_ps == eager.per_core_vector_busy_ps
    assert [
        (record.time_ps, record.target, record.kind, repr(record.payload))
        for record in streamed_kernel.trace.records
    ] == [
        (record.time_ps, record.target, record.kind, repr(record.payload))
        for record in eager_kernel.trace.records
    ]


def test_streaming_token_state_is_bounded_when_task_count_grows() -> None:
    observations = []
    for size in (8, 16, 32):
        block = lower_dit_block(_gemm_workload(size, size, 8), _tile_lowering())
        _accumulator, kernel = _run_lowered(block, global_sram_bytes=64)
        snapshot = kernel.snapshot()
        executor = next(
            component
            for name, component in snapshot["components"].items()
            if name.startswith("tile_event_executor")
        )
        observations.append(
            (
                executor["completed_tasks"],
                snapshot["peak_tokens"],
                len(snapshot["tokens"]),
            )
        )
    assert [item[0] for item in observations] == [8, 32, 128]
    assert max(item[1] for item in observations) <= 45
    assert {item[2] for item in observations} == {12}


def test_14b_lowering_keeps_136m_tasks_lazy() -> None:
    workload = load_ai_workload_config("wan21_14b_480p")
    hardware = load_hardware_config("modeled_asic_3d")
    wan = workload.to_wan_config()
    config = _attention_lowering()
    config = replace(
        config,
        tile_m=64,
        tile_n=64,
        tile_k=64,
        vector_chunk=512,
        element_bytes=wan.element_bytes,
        gemm_element_bytes=1,
        static_weight_element_bytes=2,
        attention_element_bytes=1,
        q_block_size=64,
        kv_block_size=64,
        local_sram_capacity_bytes=hardware.local_sram_capacity_bytes,
        sram_capacity_bytes=hardware.global_sram_mb * 1024 * 1024,
    )
    block = lower_dit_block(build_wan_block(wan, 0), config)
    task_count = sum(operator.task_stream.task_count for operator in block.operators)
    assert task_count == 136_707_240
    assert all(operator.task_stream is not None for operator in block.operators)
    assert all(not isinstance(operator.tasks, tuple) for operator in block.operators)
    assert max(
        len(tuple(operator.task_stream.iter_group(0))) for operator in block.operators
    ) <= 4_608
