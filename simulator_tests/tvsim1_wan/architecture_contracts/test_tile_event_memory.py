"""Architecture contracts for the uncompressed tile-event execution path."""

from __future__ import annotations

from dataclasses import replace

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import DiTDispatcher, _RunAccumulator
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.router import MemoryRouter
from model_validation.runners.tvsim1_wan.run_tile_event_memory_validation import run_validation
from model_validation.runners.tvsim1_wan.run_tile_event_memory_validation import _simulate
from model_validation.runners.tvsim1_wan.run_tile_event_memory_validation import _static_weight_gemm_workload


def _gemm_workload(m: int, n: int, k: int) -> WorkloadIR:
    return WorkloadIR(
        "1.0",
        (
            TensorIR("a", (m, k), "int8"),
            TensorIR("b", (k, n), "int8"),
            TensorIR("c", (m, n), "int8", producer="gemm"),
        ),
        (OpIR("gemm", "gemm", ("a", "b"), ("c",), attrs={"m": m, "n": n, "k": k}),),
        {"dtype": "int8", "block_index": 0},
    )


def _resource_config(
    *,
    num_cores: int = 1,
    banks: int = 4,
    noc_credits: int = 16,
    dma_outstanding: int = 8,
    dma_burst_bytes: int = 4,
) -> ResourceGraphConfig:
    return ResourceGraphConfig(
        num_cores=num_cores,
        pe_rows=4,
        pe_cols=4,
        cycle_ps=1_000,
        dtype="int8",
        sram_capacity_bytes=1 << 20,
        sram_num_banks=banks,
        sram_latency_ps=500,
        sram_bank_queue_depth=64,
        sram_interleave_bytes=4,
        local_sram_capacity_bytes=1 << 16,
        local_sram_num_banks=banks,
        local_sram_latency_ps=500,
        local_sram_bank_queue_depth=64,
        local_sram_interleave_bytes=4,
        system_dma_burst_bytes=dma_burst_bytes,
        system_dma_max_outstanding=dma_outstanding,
        system_dma_queue_depth=32,
        dma_burst_bytes=dma_burst_bytes,
        dma_max_outstanding=dma_outstanding,
        dma_queue_depth=32,
        noc_credits=noc_credits,
        noc_link_bytes_per_cycle=0,
    )


def _run(
    workload: WorkloadIR,
    resource_config: ResourceGraphConfig,
    *,
    tile_k: int = 4,
    buffer_slots: int = 2,
) -> tuple[_RunAccumulator, ResourceGraph]:
    graph = ResourceGraph(resource_config)
    router = MemoryRouter(
        create_memory_backends(fixed_latency_ps=10, max_outstanding=128)
    )
    lowering = LoweringConfig(
        tile_m=4,
        tile_n=4,
        tile_k=tile_k,
        vector_chunk=4,
        element_bytes=1,
        memory_timing_mode="tile_events",
        tile_buffer_slots=buffer_slots,
    )
    dispatcher = DiTDispatcher(
        (workload,),
        lowering,
        resource_config.cycle_ps,
        router,
        resource_graph=graph,
        scheduler=RoundRobinScheduler(graph.num_cores),
        trace_enabled=False,
    )
    kernel = EventKernel(trace_enabled=False)
    router.register_backends(kernel)
    graph.register(kernel)
    accumulator = _RunAccumulator()
    dispatcher._simulate_block(0, 0, 0, accumulator, kernel=kernel)
    return accumulator, graph


def test_gemm_schedule_preserves_strides_and_partial_sum_residency() -> None:
    workload = _gemm_workload(4, 4, 8)
    lowered = lower_dit_block(
        workload,
        LoweringConfig(
            tile_m=4,
            tile_n=4,
            tile_k=4,
            vector_chunk=4,
            element_bytes=1,
            memory_timing_mode="tile_events",
        ),
    )
    schedule = lowered.operators[0].task_memory_schedule
    assert schedule is not None
    assert len(schedule.tasks) == 2
    first, final = schedule.tasks
    assert [operand.value_id for operand in first.operands] == ["A", "B"]
    assert [operand.value_id for operand in final.operands] == ["A", "B", "partial_C"]
    assert first.result.buffer_id is None
    assert final.result.buffer_id == "C"
    assert len(first.operands[0].spans) == 4
    assert [span.offset_bytes for span in first.operands[0].spans] == [0, 8, 16, 24]


def test_one_tile_times_every_memory_level_without_double_counting() -> None:
    accumulator, graph = _run(_gemm_workload(4, 4, 4), _resource_config())
    core = graph.cores[0]

    # Global SRAM: 32 B input landing + 16 B result write, mirrored by
    # 32 B tile operand reads + 16 B final drain.
    assert graph.global_sram.write_bytes == 48
    assert graph.global_sram.read_bytes == 48
    # Local SRAM and RF count only explicit timed events in this mode.
    assert core.local_sram.write_bytes == 48
    assert core.local_sram.read_bytes == 48
    assert core.rf.write_bytes == 32
    assert core.rf.read_bytes == 16
    assert accumulator.local_sram_write_bytes == 48
    assert accumulator.local_sram_read_bytes == 48
    assert accumulator.rf_write_bytes == 32
    assert accumulator.rf_read_bytes == 16
    assert accumulator.gemm_macs == 64


def test_k_folds_keep_partial_local_and_write_global_only_once() -> None:
    accumulator, graph = _run(_gemm_workload(4, 4, 8), _resource_config())
    core = graph.cores[0]

    # 128 MACs split over two folds.  Only the final 16 B C tile reaches
    # Global SRAM; the intermediate 16 B partial is local-SRAM traffic.
    assert accumulator.gemm_macs == 128
    assert graph.global_sram.write_bytes == 80
    assert graph.global_sram.read_bytes == 80
    assert core.local_sram.write_bytes == 96
    assert core.local_sram.read_bytes == 96
    assert core.rf.write_bytes == 80
    assert core.rf.read_bytes == 32


def test_two_buffer_slots_overlap_prefetch_with_compute() -> None:
    workload = _gemm_workload(8, 8, 8)
    single, _ = _run(workload, _resource_config(), buffer_slots=1)
    double, _ = _run(workload, _resource_config(), buffer_slots=2)
    assert double.now_ps < single.now_ps


def test_operand_regions_stream_from_offchip_and_reuse_resident_rows() -> None:
    accumulator, _graph, kernel = _simulate(
        _gemm_workload(8, 8, 4),
        _resource_config(),
        trace_enabled=True,
    )
    manager = next(
        snapshot
        for name, snapshot in kernel.snapshot()["components"].items()
        if name.startswith("streaming_residency")
    )
    pool = manager["pools"]["global_sram"]

    assert accumulator.memory_bytes_by_space["LPDDR5"]["read"] == 64
    assert pool["load_misses"] == 16
    assert pool["reserve_misses"] == 16
    assert pool["hits"] == 16
    assert pool["evictions"] == 0
    assert pool["all_regions_in_bounds"]

    assert kernel.trace is not None
    first_compute = min(
        record.time_ps for record in kernel.trace.records if record.kind == "tile_issue"
    )
    last_region_fetch = max(
        record.time_ps
        for record in kernel.trace.records
        if record.target.startswith("streaming_residency")
        and record.kind == "offchip_done"
    )
    assert first_compute < last_region_fetch
    first_output_write = min(
        record.time_ps
        for record in kernel.trace.records
        if record.kind == "write_offchip_result"
    )
    last_compute = max(
        record.time_ps for record in kernel.trace.records if record.kind == "tile_issue"
    )
    assert first_output_write < last_compute


def test_global_residency_capacity_causes_refill_without_address_wraparound() -> None:
    config = replace(_resource_config(), sram_capacity_bytes=32)
    accumulator, _graph, kernel = _simulate(_gemm_workload(8, 8, 4), config)
    manager = next(
        snapshot
        for name, snapshot in kernel.snapshot()["components"].items()
        if name.startswith("streaming_residency")
    )
    pool = manager["pools"]["global_sram"]

    assert pool["peak_resident_bytes"] == 32
    assert pool["resident_bytes"] <= pool["capacity_bytes"]
    assert pool["capacity_stalls"] > 0
    assert pool["evictions"] > 0
    assert pool["all_regions_in_bounds"]
    assert accumulator.memory_bytes_by_space["LPDDR5"]["read"] > 64


def test_weight_buffer_refills_when_static_weights_exceed_physical_capacity() -> None:
    accumulator, _graph, kernel = _simulate(
        _static_weight_gemm_workload(8, 8, 4),
        _resource_config(),
        weight_buffer_capacity_bytes=16,
    )
    components = kernel.snapshot()["components"]
    manager = next(
        snapshot
        for name, snapshot in components.items()
        if name.startswith("streaming_residency")
    )
    pool = manager["pools"]["weight_buffer"]
    weight_buffer = components["cluster_weight_buffer"]

    assert pool["capacity_bytes"] == 16
    assert pool["peak_resident_bytes"] == 16
    assert pool["capacity_stalls"] > 0
    assert pool["evictions"] > 0
    assert pool["all_regions_in_bounds"]
    assert weight_buffer["capacity_retry_count"] == 0
    assert accumulator.memory_bytes_by_space["HB-WMEM"]["read"] > 32


def test_tile_events_expose_bank_noc_and_dma_contention() -> None:
    workload = _gemm_workload(8, 8, 8)
    relaxed, _ = _run(
        workload,
        _resource_config(
            num_cores=2,
            banks=8,
            noc_credits=64,
            dma_outstanding=16,
            dma_burst_bytes=2,
        ),
    )
    one_bank, _ = _run(
        workload,
        _resource_config(
            num_cores=2,
            banks=1,
            noc_credits=64,
            dma_outstanding=16,
            dma_burst_bytes=2,
        ),
    )
    one_credit, _ = _run(
        workload,
        _resource_config(
            num_cores=2,
            banks=8,
            noc_credits=1,
            dma_outstanding=16,
            dma_burst_bytes=2,
        ),
    )
    one_outstanding, _ = _run(
        workload,
        _resource_config(
            num_cores=2,
            banks=8,
            noc_credits=64,
            dma_outstanding=1,
            dma_burst_bytes=2,
        ),
    )
    assert one_bank.now_ps > relaxed.now_ps
    assert one_credit.now_ps > relaxed.now_ps
    assert one_outstanding.now_ps > relaxed.now_ps


def test_vector_register_dependencies_are_pinned_to_the_producer_core() -> None:
    workload = WorkloadIR(
        "1.0",
        (
            TensorIR("input", (2, 8), "int8"),
            TensorIR("output", (2, 8), "int8", producer="softmax"),
        ),
        (
            OpIR(
                "softmax",
                "softmax",
                ("input",),
                ("output",),
                attrs={"rows": 2, "columns": 8, "input_count": 1},
            ),
        ),
        {"dtype": "int8", "block_index": 0},
    )
    operator = lower_dit_block(
        workload,
        LoweringConfig(
            tile_m=4,
            tile_n=4,
            tile_k=4,
            vector_chunk=4,
            element_bytes=1,
        ),
    ).operators[0]
    assignment = RoundRobinScheduler(2).assign(operator)
    producer_by_register = {
        register: task.instruction_id
        for task in operator.tasks
        for register in task.writes
    }
    for task in operator.tasks:
        for register in task.reads:
            producer = producer_by_register.get(register)
            if producer is not None:
                assert assignment[task.instruction_id] == assignment[producer]


def test_vector_multi_input_bytes_are_explicit_task_accesses() -> None:
    workload = WorkloadIR(
        "1.0",
        (
            TensorIR("left", (8,), "int8"),
            TensorIR("right", (8,), "int8"),
            TensorIR("output", (8,), "int8", producer="add"),
        ),
        (
            OpIR(
                "add",
                "vector",
                ("left", "right"),
                ("output",),
                attrs={"operation": "vadd", "elements": 8, "input_count": 2},
            ),
        ),
        {"dtype": "int8", "block_index": 0},
    )
    accumulator, graph = _run(workload, _resource_config(num_cores=2))
    assert sum(core.rf.write_bytes for core in graph.cores) == 16
    assert sum(core.rf.read_bytes for core in graph.cores) == 8
    assert accumulator.vector_elements == 8


def test_tile_event_validation_evidence_gate() -> None:
    evidence = run_validation()
    assert evidence["all_checks_pass"], evidence
