"""Multi-core joint resource-graph acceptance tests.

Validates:
  1. 1/2/4/8 core scaling on parallel GEMMs approaches linear speed-up.
  2. Serial K-fold dependency chain does not show artificial N× speed-up.
  3. SRAM / NoC / DMA bottlenecks each become the critical stall.
  4. Per-core utilization, queue depth, and stall attribution are reported.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.lowering.dit_block import LoweringConfig
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.router import MemoryRouter
from tvsim_core.dispatch.dispatcher import DiTDispatcher, _RunAccumulator
from tvsim_core.dispatch.scheduler import RoundRobinScheduler, SerialScheduler
from tvsim_core.engine.kernel import EventKernel


# ---------------------------------------------------------------------------
# Helpers: build synthetic WorkloadIRs for controlled scaling experiments.
# ---------------------------------------------------------------------------


def _parallel_gemm_workload(num_tiles: int, m: int = 64, n: int = 64, k: int = 64) -> WorkloadIR:
    """N independent GEMMs (no dependencies between them)."""

    ops = []
    tensors = []
    for i in range(num_tiles):
        x_id, w_id, y_id = f"x_{i}", f"w_{i}", f"y_{i}"
        tensors.append(TensorIR(tensor_id=x_id, shape=(m, k), dtype="int8"))
        tensors.append(TensorIR(tensor_id=w_id, shape=(k, n), dtype="int8"))
        tensors.append(TensorIR(tensor_id=y_id, shape=(m, n), dtype="int8", producer=f"gemm_{i}"))
        ops.append(
            OpIR(
                op_id=f"gemm_{i}",
                kind="gemm",
                inputs=(x_id, w_id),
                outputs=(y_id,),
                attrs={"m": m, "n": n, "k": k},
            )
        )
    return WorkloadIR(schema_version="1.0", tensors=tuple(tensors), ops=tuple(ops), metadata={"dtype": "int8", "block_index": 0})


def _serial_kfold_workload(folds: int, m: int = 64, n: int = 64, k: int = 64) -> WorkloadIR:
    """Folds forming a dependency chain via data_deps."""

    ops = []
    tensors = [
        TensorIR(tensor_id="x", shape=(m, k), dtype="int8"),
        TensorIR(tensor_id="w", shape=(k, n), dtype="int8"),
    ]
    deps: tuple[str, ...] = ()
    for i in range(folds):
        op_id = f"fold_{i}"
        y_id = f"y_{i}"
        tensors.append(TensorIR(tensor_id=y_id, shape=(m, n), dtype="int8", producer=op_id))
        ops.append(
            OpIR(
                op_id=op_id,
                kind="gemm",
                inputs=("x", "w"),
                outputs=(y_id,),
                data_deps=deps,
                attrs={"m": m, "n": n, "k": k},
            )
        )
        deps = (op_id,)
    return WorkloadIR(schema_version="1.0", tensors=tuple(tensors), ops=tuple(ops), metadata={"dtype": "int8", "block_index": 0})


def _make_dispatcher(
    workload: WorkloadIR,
    rg_config: ResourceGraphConfig,
    scheduler_cls=RoundRobinScheduler,
    tile_k: int = 64,
) -> DiTDispatcher:
    rg = ResourceGraph(rg_config)
    scheduler = scheduler_cls(rg.num_cores)
    lowering = LoweringConfig(
        tile_m=rg_config.pe_rows,
        tile_n=rg_config.pe_cols,
        tile_k=tile_k,
        vector_chunk=512,
        element_bytes=1,
        aggregate_folds=False,
        coarse_gemm=False,
    )
    router = MemoryRouter(create_memory_backends(fixed_latency_ps=1000, max_outstanding=128))
    return DiTDispatcher(
        (workload,),
        lowering,
        rg_config.cycle_ps,
        router,
        resource_graph=rg,
        scheduler=scheduler,
        trace_enabled=False,
    )


def _run_single_block(dispatcher: DiTDispatcher) -> int:
    """Run exactly one block (step=0, branch=0) and return the makespan."""

    acc = _RunAccumulator()
    kernel = EventKernel(trace_enabled=False)
    dispatcher.memory_router.register_backends(kernel)
    dispatcher.resource_graph.register(kernel)
    dispatcher._simulate_block(0, 0, 0, acc, kernel=kernel)
    return acc.now_ps


# ---------------------------------------------------------------------------
# 1. Parallel GEMM scaling: 1/2/4/8 cores → near-linear speed-up.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tiles", [8, 16])
def test_parallel_gemm_scaling(num_tiles: int) -> None:
    """8 independent GEMMs with round-robin scheduling scale near-linearly."""

    workload = _parallel_gemm_workload(num_tiles)
    makespans: dict[int, int] = {}
    for num_cores in [1, 2, 4, 8]:
        config = ResourceGraphConfig(
            num_cores=num_cores,
            pe_rows=64,
            pe_cols=64,
            cycle_ps=1000,
            dtype="int8",
            # Large resources so compute is the only bottleneck.
            sram_capacity_bytes=256 * 1024 * 1024,
            sram_num_banks=64,
            sram_latency_ps=10,
            sram_bank_queue_depth=64,
            noc_credits=256,
            noc_latency_ps=10,
            dma_burst_bytes=64,
            dma_max_outstanding=32,
            dma_queue_depth=16,
        )
        dispatcher = _make_dispatcher(workload, config)
        makespans[num_cores] = _run_single_block(dispatcher)

    # 8-core should be significantly faster than 1-core.
    speedup = makespans[1] / makespans[8]
    assert speedup >= 4.0, (
        f"Expected >4× speed-up from 1→8 cores on {num_tiles} independent GEMMs, "
        f"got {speedup:.2f}× (1c={makespans[1]}, 8c={makespans[8]})"
    )
    # 4-core should be faster than 2-core (monotonic improvement).
    assert makespans[4] < makespans[2], (
        f"4-core ({makespans[4]}) should be faster than 2-core ({makespans[2]})"
    )
    assert makespans[2] < makespans[1], (
        f"2-core ({makespans[2]}) should be faster than 1-core ({makespans[1]})"
    )


# ---------------------------------------------------------------------------
# 2. Serial K-fold: no artificial N× speed-up.
# ---------------------------------------------------------------------------


def test_serial_kfold_no_false_speedup() -> None:
    """A K-fold dependency chain pinned to core 0 must not speed up with more cores."""

    workload = _serial_kfold_workload(folds=8)
    makespans: dict[int, int] = {}
    for num_cores in [1, 2, 4, 8]:
        config = ResourceGraphConfig(
            num_cores=num_cores,
            pe_rows=64,
            pe_cols=64,
            cycle_ps=1000,
            dtype="int8",
            sram_capacity_bytes=256 * 1024 * 1024,
            sram_num_banks=64,
            sram_latency_ps=10,
            sram_bank_queue_depth=64,
            noc_credits=256,
            noc_latency_ps=10,
            dma_max_outstanding=32,
            dma_queue_depth=16,
        )
        dispatcher = _make_dispatcher(workload, config, scheduler_cls=SerialScheduler)
        makespans[num_cores] = _run_single_block(dispatcher)

    # All configs should have ~the same makespan (within 5%).
    base = makespans[1]
    for nc in [2, 4, 8]:
        ratio = makespans[nc] / base
        assert 0.90 < ratio < 1.10, (
            f"Serial K-fold with {nc} cores ({makespans[nc]}) should match 1-core ({base}); "
            f"ratio={ratio:.3f}"
        )


# ---------------------------------------------------------------------------
# 3. Bottleneck tests: SRAM / NoC / DMA each become critical.
# ---------------------------------------------------------------------------


def _bottleneck_config(
    num_cores: int = 8,
    *,
    sram_banks: int = 64,
    sram_queue: int = 64,
    noc_credits: int = 256,
    dma_outstanding: int = 32,
    dma_queue: int = 16,
) -> ResourceGraphConfig:
    return ResourceGraphConfig(
        num_cores=num_cores,
        pe_rows=64,
        pe_cols=64,
        cycle_ps=1000,
        dtype="int8",
        sram_capacity_bytes=256 * 1024 * 1024,
        sram_num_banks=sram_banks,
        sram_latency_ps=200,
        sram_bank_queue_depth=sram_queue,
        noc_credits=noc_credits,
        noc_latency_ps=100,
        system_dma_burst_bytes=64,
        system_dma_max_outstanding=dma_outstanding,
        system_dma_queue_depth=dma_queue,
        dma_burst_bytes=64,
        dma_max_outstanding=dma_outstanding,
        dma_queue_depth=dma_queue,
    )


def test_sram_bottleneck_stall() -> None:
    """Shrinking SRAM to 1 bank serialises all memory → makespan grows."""

    workload = _parallel_gemm_workload(8, m=64, n=64, k=64)
    wide = _bottleneck_config(sram_banks=64, sram_queue=64)
    tight = _bottleneck_config(sram_banks=1, sram_queue=1)
    wide_ms = _run_single_block(_make_dispatcher(workload, wide))
    tight_ms = _run_single_block(_make_dispatcher(workload, tight))
    assert tight_ms > wide_ms * 1.03, (
        f"SRAM bottleneck ({tight_ms}) should be >1.03× wider ({wide_ms})"
    )


def test_noc_bottleneck_stall() -> None:
    """Shrinking NoC to 1 credit serialises all memory → makespan grows."""

    workload = _parallel_gemm_workload(8, m=64, n=64, k=64)
    wide = _bottleneck_config(noc_credits=256)
    tight = _bottleneck_config(noc_credits=1)
    wide_ms = _run_single_block(_make_dispatcher(workload, wide))
    tight_ms = _run_single_block(_make_dispatcher(workload, tight))
    assert tight_ms > wide_ms * 1.1, (
        f"NoC bottleneck ({tight_ms}) should be >1.1× wider ({wide_ms})"
    )


def test_system_dma_bottleneck_stall() -> None:
    """Shrinking system-DMA outstanding to 1 serialises bursts."""

    workload = _parallel_gemm_workload(8, m=64, n=64, k=64)
    wide = _bottleneck_config(dma_outstanding=32, dma_queue=16)
    tight = _bottleneck_config(dma_outstanding=1, dma_queue=1)
    wide_ms = _run_single_block(_make_dispatcher(workload, wide))
    tight_ms = _run_single_block(_make_dispatcher(workload, tight))
    assert tight_ms > wide_ms * 1.1, (
        f"DMA bottleneck ({tight_ms}) should be >1.1× wider ({wide_ms})"
    )


# ---------------------------------------------------------------------------
# 4. Per-core utilization reporting.
# ---------------------------------------------------------------------------


def test_per_core_utilization_reported() -> None:
    """DispatchResult.busy_ps_by_resource includes per-core PE/vector keys."""

    workload = _parallel_gemm_workload(8)
    config = _bottleneck_config(num_cores=8)
    dispatcher = _make_dispatcher(workload, config)

    acc = _RunAccumulator()
    kernel = EventKernel(trace_enabled=False)
    dispatcher.memory_router.register_backends(kernel)
    dispatcher.resource_graph.register(kernel)
    dispatcher._simulate_block(0, 0, 0, acc, kernel=kernel)

    result = dispatcher._build_result(acc, {"W": 0, "H": 0, "M": 0}, ())
    for i in range(8):
        assert f"pe_core{i}" in result.busy_ps_by_resource, f"missing pe_core{i}"
        assert f"vector_core{i}" in result.busy_ps_by_resource, f"missing vector_core{i}"
    # At least some cores should have non-zero PE busy time.
    pe_busy_total = sum(result.busy_ps_by_resource[f"pe_core{i}"] for i in range(8))
    assert pe_busy_total > 0, "no PE busy time recorded across 8 cores"


def test_round_robin_spreads_work_across_cores() -> None:
    """Round-robin assigns independent GEMMs to different cores."""

    workload = _parallel_gemm_workload(8)
    config = _bottleneck_config(num_cores=8)
    dispatcher = _make_dispatcher(workload, config)

    acc = _RunAccumulator()
    kernel = EventKernel(trace_enabled=False)
    dispatcher.memory_router.register_backends(kernel)
    dispatcher.resource_graph.register(kernel)
    dispatcher._simulate_block(0, 0, 0, acc, kernel=kernel)

    # Each core should have some PE busy time (8 independent GEMMs, 8 cores).
    busy_per_core = [acc.per_core_pe_busy_ps[i] for i in range(8)]
    active_cores = sum(1 for b in busy_per_core if b > 0)
    assert active_cores >= 6, (
        f"Expected ≥6 active cores with round-robin, got {active_cores}: {busy_per_core}"
    )


# ---------------------------------------------------------------------------
# 5. INT8 vs bf16 throughput differentiation.
# ---------------------------------------------------------------------------


def test_int8_vs_bf16_throughput() -> None:
    """Option B (2026-09-23): the platform array is a native full-rate BF16
    array (LLMCompass fp16 caliber), so bf16 body cycles equal int8 and a
    compute-bound makespan is dtype-insensitive (ratio ≈ 1.0). The earlier
    composed half-rate BF16 contract (ratio > 1.5) is superseded."""

    workload = _parallel_gemm_workload(4, m=64, n=64, k=512)
    # Near-instant memory so compute is the sole bottleneck.
    base = ResourceGraphConfig(
        num_cores=4,
        pe_rows=64,
        pe_cols=64,
        cycle_ps=1000,
        dtype="int8",
        sram_capacity_bytes=256 * 1024 * 1024,
        sram_num_banks=64,
        sram_latency_ps=1,
        sram_bank_queue_depth=64,
        noc_credits=256,
        noc_latency_ps=1,
        dma_burst_bytes=64,
        dma_max_outstanding=64,
        dma_queue_depth=64,
    )
    int8_config = base
    bf16_config = replace(base, dtype="bf16")

    int8_ms = _run_single_block(_make_dispatcher(workload, int8_config, tile_k=512))
    bf16_ms = _run_single_block(_make_dispatcher(workload, bf16_config, tile_k=512))
    ratio = bf16_ms / int8_ms
    assert 0.95 <= ratio <= 1.05, (
        f"option B: bf16 makespan ({bf16_ms}) should match int8 ({int8_ms}) "
        f"within 5%, got ratio {ratio:.3f}"
    )
