"""Contracts for capacity-bounded blockwise attention event execution."""

from __future__ import annotations

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import DiTDispatcher, _RunAccumulator
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.lowering.gemm import GemmTile
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.router import MemoryRouter


def _attention_workload(tokens: int = 8, heads: int = 1, head_dim: int = 4) -> WorkloadIR:
    score_elements = heads * tokens * tokens
    projected_elements = heads * tokens * head_dim
    return WorkloadIR(
        "1.0",
        (
            TensorIR("q", (heads, tokens, head_dim), "int8"),
            TensorIR("k", (heads, tokens, head_dim), "int8"),
            TensorIR("scores", (heads, tokens, tokens), "int8", producer="qk"),
            TensorIR(
                "probabilities",
                (heads, tokens, tokens),
                "int8",
                producer="softmax",
            ),
            TensorIR("value", (heads, tokens, head_dim), "int8"),
            TensorIR("output", (heads, tokens, head_dim), "int8", producer="pv"),
        ),
        (
            OpIR(
                "qk",
                "gemm",
                ("q", "k"),
                ("scores",),
                attrs={
                    "m": tokens,
                    "n": tokens,
                    "k": head_dim,
                    "batch": heads,
                    "attention_role": "qk",
                },
            ),
            OpIR(
                "softmax",
                "softmax",
                ("scores",),
                ("probabilities",),
                data_deps=("qk",),
                attrs={
                    "rows": heads * tokens,
                    "columns": tokens,
                    "input_count": 1,
                    "attention_role": "softmax",
                },
            ),
            OpIR(
                "pv",
                "gemm",
                ("probabilities", "value"),
                ("output",),
                data_deps=("softmax",),
                attrs={
                    "m": tokens,
                    "n": head_dim,
                    "k": tokens,
                    "batch": heads,
                    "attention_role": "pv",
                },
            ),
        ),
        {
            "dtype": "int8",
            "block_index": 0,
            "score_elements": score_elements,
            "projected_elements": projected_elements,
        },
    )


def _lowering() -> LoweringConfig:
    return LoweringConfig(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=4,
        element_bytes=1,
        gemm_element_bytes=1,
        attention_element_bytes=1,
        aggregate_folds=False,
        coarse_gemm=False,
        coarse_vector=False,
        memory_timing_mode="tile_events",
        tile_buffer_slots=2,
        attention_mode="fused_tiled",
        q_block_size=4,
        kv_block_size=4,
        local_sram_capacity_bytes=4096,
        local_sram_banks=4,
        local_sram_interleave_bytes=4,
    )


def _resource_config(global_sram_bytes: int) -> ResourceGraphConfig:
    return ResourceGraphConfig(
        num_cores=1,
        pe_rows=4,
        pe_cols=4,
        cycle_ps=1_000,
        dtype="int8",
        sram_capacity_bytes=global_sram_bytes,
        sram_num_banks=4,
        sram_latency_ps=500,
        sram_bank_queue_depth=64,
        sram_interleave_bytes=4,
        local_sram_capacity_bytes=4096,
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
        noc_latency_ps=10,
    )


def _simulate(global_sram_bytes: int):
    graph = ResourceGraph(_resource_config(global_sram_bytes))
    router = MemoryRouter(
        create_memory_backends(fixed_latency_ps=10, max_outstanding=128)
    )
    dispatcher = DiTDispatcher(
        (_attention_workload(),),
        _lowering(),
        1_000,
        router,
        resource_graph=graph,
        scheduler=RoundRobinScheduler(1),
        trace_enabled=False,
    )
    kernel = EventKernel(trace_enabled=False)
    router.register_backends(kernel)
    graph.register(kernel)
    accumulator = _RunAccumulator()
    dispatcher._simulate_block(0, 0, 0, accumulator, kernel=kernel)
    snapshots = kernel.snapshot()["components"]
    residency = next(
        snapshot
        for name, snapshot in snapshots.items()
        if name.startswith("streaming_residency")
    )
    attention_executor = next(
        snapshot
        for snapshot in snapshots.values()
        if isinstance(snapshot, dict)
        and snapshot.get("operator", "").endswith("pv")
    )
    return accumulator, residency["pools"]["global_sram"], attention_executor


def test_micro_example_has_exact_block_dag_and_no_quadratic_binding() -> None:
    block = lower_dit_block(_attention_workload(), _lowering())
    assert len(block.operators) == 1
    attention = block.operators[0]
    assert attention.kind == "attention"
    assert attention.metadata["schedule"] == "blockwise_online_softmax"
    assert attention.metadata["q_blocks"] == 2
    assert attention.metadata["kv_blocks"] == 2
    assert not attention.metadata["materialized_score_buffer"]
    assert not attention.metadata["materialized_probability_buffer"]

    schedule = attention.task_memory_schedule
    assert schedule is not None
    assert {buffer.buffer_id for buffer in schedule.buffers} == {"Q", "K", "V", "O"}
    assert {buffer.tensor_id for buffer in schedule.buffers} == {
        "q",
        "k",
        "value",
        "output",
    }
    assert [transfer.size_bytes for transfer in attention.memory_transfers] == [32] * 4
    assert [transfer.is_write for transfer in attention.memory_transfers] == [
        False,
        False,
        False,
        True,
    ]

    qk_macs = sum(
        task.macs
        for task in attention.tasks
        if isinstance(task, GemmTile) and ".qk." in task.tile_id
    )
    pv_macs = sum(
        task.macs
        for task in attention.tasks
        if isinstance(task, GemmTile) and ".pv.n" in task.tile_id
    )
    assert qk_macs == 1 * 8 * 8 * 4
    assert pv_macs == 1 * 8 * 8 * 4
    assert attention.macs == 512

    output_tasks = [task for task in schedule.tasks if task.result.buffer_id == "O"]
    assert len(output_tasks) == 2
    assert sum(task.result.size_bytes for task in output_tasks) == 32
    assert all(
        task.result.buffer_id is None
        for task in schedule.tasks
        if ".softmax." in task.task_id
    )


def test_each_kv_block_waits_for_prior_pv_accumulation() -> None:
    attention = lower_dit_block(_attention_workload(), _lowering()).operators[0]
    tasks = {
        (getattr(task, "tile_id", None) or task.instruction_id): task
        for task in attention.tasks
    }
    first_pv_id = "pv.h0.q0.kv0.pv.n0.k0"
    next_qk_id = "pv.h0.q0.kv4.qk.k0"
    assert tasks[next_qk_id].depends_on == (f"{first_pv_id}.done",)

    schedules = attention.task_memory_schedule.task_map()
    next_norm = schedules["pv.h0.q0.kv4.softmax.normalize_update"]
    running_state = next(
        operand for operand in next_norm.operands if operand.value_id == "running_stats"
    )
    assert running_state.producer_task_id == "pv.h0.q0.kv0.softmax.normalize_update"

    rescale_id = "pv.h0.q0.kv4.softmax.rescale_o.n0"
    rescale = schedules[rescale_id]
    assert {operand.value_id for operand in rescale.operands} == {
        "partial_O",
        "running_scale",
    }
    next_pv = tasks["pv.h0.q0.kv4.pv.n0.k0"]
    assert f"{rescale_id}.done" in next_pv.depends_on


def test_global_capacity_causes_real_refill_without_score_spill() -> None:
    ample, ample_pool, ample_executor = _simulate(1 << 20)
    constrained, constrained_pool, constrained_executor = _simulate(64)

    assert ample.memory_bytes_by_space["LPDDR5"] == {"read": 96, "write": 32}
    assert constrained.memory_bytes_by_space["LPDDR5"]["read"] > 96
    assert constrained.memory_bytes_by_space["LPDDR5"]["write"] == 32
    assert constrained.gemm_macs == ample.gemm_macs == 512
    assert constrained.vector_elements == ample.vector_elements == 384
    assert ample_pool["evictions"] == 0
    assert constrained_pool["evictions"] > 0
    assert constrained_pool["peak_resident_bytes"] <= 64
    assert constrained_pool["all_regions_in_bounds"]
    assert set(constrained_executor["buffer_bindings"]) == {"Q", "K", "V", "O"}
    assert ample_executor["local_result_pool"]["live_allocations"] == 0
    assert constrained_executor["local_result_pool"]["live_allocations"] == 0
