from __future__ import annotations

from tvsim_core.arch.pe_array import PEArray
from tvsim_core.arch.vector_pipeline import VectorPipeline
from tvsim_core.lowering.gemm import GemmOp, lower_gemm
from tvsim_core.lowering.vector import (
    VectorInstruction,
    VectorOp,
    lower_softmax,
    lower_softmax_coarse,
    lower_vector,
    lower_vector_coarse,
)
from tvsim_core.engine.event import Accepted, Retry
from tvsim_core.engine.kernel import EventKernel


def test_small_gemm_has_hand_calculated_output_stationary_cycles() -> None:
    (tile,) = lower_gemm(GemmOp("small", 2, 2, 2, 2, 2, 2))
    assert tile.macs == 8
    assert (tile.fill_cycles, tile.body_cycles, tile.drain_cycles) == (1, 2, 1)
    assert tile.total_cycles == 4

    kernel = EventKernel()
    array = PEArray(rows=2, cols=2, cycle_ps=1, issue_queue_depth=1)
    kernel.register(array)
    assert isinstance(array.try_accept(tile, 0, kernel), Accepted)
    assert kernel.run(require_tokens=(tile.completion_token,)) == 4
    assert [(record.phase, record.cycles) for record in array.phase_records] == [
        ("fill", 1),
        ("body", 2),
        ("drain", 1),
    ]


def test_non_integral_tiles_charge_physical_array_pass_edges() -> None:
    tiles = lower_gemm(GemmOp("edge", 3, 5, 3, 2, 4, 2))
    assert len(tiles) == 8  # ceil(3/2) * ceil(5/4) * ceil(3/2)
    assert sum(tile.macs for tile in tiles) == 3 * 5 * 3

    edge = next(
        tile
        for tile in tiles
        if (tile.m_start, tile.n_start, tile.k_start) == (2, 4, 2)
    )
    # MAC accounting stays live-only; skew follows the physical pass dims.
    assert (edge.m_size, edge.n_size, edge.k_size) == (1, 1, 1)
    assert (edge.fill_cycles, edge.body_cycles, edge.drain_cycles) == (1, 1, 3)


def test_k_folds_form_and_obey_accumulation_dependency_chain() -> None:
    tiles = lower_gemm(GemmOp("folded", 2, 2, 4, 2, 2, 2))
    assert len(tiles) == 2
    assert tiles[0].depends_on == ()
    assert tiles[1].depends_on == (tiles[0].completion_token,)
    assert tiles[1].is_final_fold

    kernel = EventKernel()
    array = PEArray(rows=2, cols=2, cycle_ps=1, issue_queue_depth=2)
    kernel.register(array)
    for tile in reversed(tiles):
        assert isinstance(array.try_accept(tile, 0, kernel), Accepted)
    kernel.run(require_tokens=tuple(tile.completion_token for tile in tiles))

    first_done = kernel.token(tiles[0].completion_token).produced_at_ps
    second_start = next(
        record.start_ps
        for record in array.phase_records
        if record.tile_id == tiles[1].tile_id and record.phase == "fill"
    )
    assert first_done == 4
    assert second_start == first_done
    assert kernel.token(tiles[1].completion_token).produced_at_ps == 8


def test_coarse_gemm_preserves_full_k_fold_pipeline_cycles() -> None:
    op = GemmOp("compressed", 3, 5, 5, 2, 4, 2)
    full_tiles = lower_gemm(op)
    (coarse_tile,) = lower_gemm(op, coarse=True)

    full_kernel = EventKernel()
    full_array = PEArray(
        rows=2,
        cols=4,
        cycle_ps=1,
        issue_queue_depth=len(full_tiles),
        completion_queue_depth=len(full_tiles),
    )
    full_kernel.register(full_array)
    for tile in full_tiles:
        assert isinstance(full_array.try_accept(tile, 0, full_kernel), Accepted)
    full_kernel.run(require_tokens=tuple(tile.completion_token for tile in full_tiles))

    coarse_kernel = EventKernel()
    coarse_array = PEArray(rows=2, cols=4, cycle_ps=1, issue_queue_depth=1)
    coarse_kernel.register(coarse_array)
    assert coarse_tile.compressed_fold_count == 3
    assert isinstance(coarse_array.try_accept(coarse_tile, 0, coarse_kernel), Accepted)
    coarse_kernel.run(require_tokens=(coarse_tile.completion_token,))

    assert coarse_array.busy_cycles == full_array.busy_cycles
    assert coarse_kernel.now_ps == full_kernel.now_ps
    assert coarse_array.local_sram_read_bytes == full_array.local_sram_read_bytes
    assert coarse_array.local_sram_write_bytes == full_array.local_sram_write_bytes
    assert coarse_array.rf_read_bytes == full_array.rf_read_bytes
    assert coarse_array.rf_write_bytes == full_array.rf_write_bytes


def test_partitioned_coarse_gemm_preserves_balanced_multicore_service() -> None:
    op = GemmOp("parallel_coarse", 128, 256, 128, 64, 64, 64)
    full_tiles = lower_gemm(op)
    coarse_tiles = lower_gemm(op, coarse=True, coarse_partitions=8)

    assert len(coarse_tiles) == 8
    assert sum(tile.macs for tile in coarse_tiles) == sum(tile.macs for tile in full_tiles)
    assert len({tile.output_tile for tile in coarse_tiles}) == 8

    completion_times = []
    for core, tile in enumerate(coarse_tiles):
        kernel = EventKernel()
        array = PEArray(
            name=f"partitioned_pe_{core}",
            rows=64,
            cols=64,
            cycle_ps=1,
            issue_queue_depth=1,
        )
        kernel.register(array)
        assert isinstance(array.try_accept(tile, 0, kernel), Accepted)
        completion_times.append(kernel.run(require_tokens=(tile.completion_token,)))

    per_output_tile_full_cycles = 2 * (63 + 64 + 63)
    assert completion_times == [per_output_tile_full_cycles] * 8


def test_partitioned_coarse_vector_and_softmax_preserve_work() -> None:
    vector_op = VectorOp("parallel_vector", 64 * 4096, 4096, ("vadd",))
    vector_instructions = lower_vector_coarse(vector_op, partitions=8)
    assert len(vector_instructions) == 8
    assert sum(item.elements for item in vector_instructions) == vector_op.elements
    assert {item.latency_cycles for item in vector_instructions} == {8}

    softmax_instructions = lower_softmax_coarse(
        "parallel_softmax", rows=16, columns=512, chunk_size=64, partitions=8
    )
    assert len(softmax_instructions) == 8
    assert sum(item.elements for item in softmax_instructions) == 16 * 512
    assert len({item.writes[0] for item in softmax_instructions}) == 8


def test_finite_input_fifo_returns_credit_wakeup_instead_of_polling() -> None:
    tiles = lower_gemm(GemmOp("fifo", 1, 2, 1, 1, 1, 1))
    kernel = EventKernel()
    array = PEArray(rows=1, cols=1, cycle_ps=1, issue_queue_depth=1)
    kernel.register(array)

    assert isinstance(array.try_accept(tiles[0], 0, kernel), Accepted)
    blocked = array.try_accept(tiles[1], 0, kernel)
    assert isinstance(blocked, Retry)
    assert blocked.reason == "pe_issue_queue_full"

    kernel.run(require_tokens=(tiles[0].completion_token, blocked.wakeup_token))
    assert kernel.token(blocked.wakeup_token).produced_at_ps == 1
    assert isinstance(array.try_accept(tiles[1], kernel.now_ps, kernel), Accepted)
    kernel.run(require_tokens=(tiles[1].completion_token,))
    assert array.issue_stalls == 1


def test_full_completion_stalls_array_until_drain_event() -> None:
    tiles = lower_gemm(GemmOp("completion_queue", 1, 2, 1, 1, 1, 1))
    kernel = EventKernel()
    array = PEArray(
        rows=1,
        cols=1,
        cycle_ps=1,
        issue_queue_depth=2,
        completion_queue_depth=1,
        output_drain_cycles=10,
    )
    kernel.register(array)
    for tile in tiles:
        array.try_accept(tile, 0, kernel)
    kernel.run(require_tokens=tuple(tile.completion_token for tile in tiles))

    assert kernel.token(tiles[0].completion_token).produced_at_ps == 1
    assert kernel.token(tiles[1].completion_token).produced_at_ps == 11
    assert array.completion_stalls == 1


def test_vector_latency_and_ii_pipeline_independent_chunks() -> None:
    instructions = tuple(
        VectorInstruction(
            f"pipe.c{chunk}",
            "vadd",
            4,
            (f"in.c{chunk}",),
            (f"out.c{chunk}",),
            latency_cycles=3,
            ii_cycles=1,
            chunk_index=chunk,
        )
        for chunk in range(3)
    )
    kernel = EventKernel()
    pipeline = VectorPipeline(cycle_ps=1, queue_depth=3)
    kernel.register(pipeline)
    for instruction in instructions:
        assert isinstance(pipeline.try_accept(instruction, 0, kernel), Accepted)
    kernel.run(require_tokens=tuple(i.completion_token for i in instructions))

    assert [record.issue_ps for record in pipeline.issue_records] == [0, 1, 2]
    assert [record.complete_ps for record in pipeline.issue_records] == [3, 4, 5]


def test_vector_scoreboard_serializes_dependent_chain() -> None:
    instructions = lower_vector(
        VectorOp("chain", 4, 4, ("vfsub", "vfmul", "vfadd")),
        {"vfsub": (2, 1), "vfmul": (3, 1), "vfadd": (1, 1)},
    )
    kernel = EventKernel()
    pipeline = VectorPipeline(cycle_ps=1, queue_depth=3)
    kernel.register(pipeline)
    for instruction in instructions:
        pipeline.try_accept(instruction, 0, kernel)
    kernel.run(require_tokens=(instructions[-1].completion_token,))

    observed = [
        (record.opcode, record.issue_ps, record.complete_ps)
        for record in pipeline.issue_records
    ]
    assert observed == [
        ("vfsub", 0, 2),
        ("vfmul", 2, 5),
        ("vfadd", 5, 6),
    ]
    assert pipeline.scoreboard_stalls > 0


def test_pe_array_reports_local_sram_and_rf_traffic() -> None:
    (tile,) = lower_gemm(GemmOp("traffic", 2, 2, 2, 2, 2, 2))
    kernel = EventKernel()
    array = PEArray(rows=2, cols=2, cycle_ps=1, issue_queue_depth=1, element_bytes=2)
    kernel.register(array)
    array.try_accept(tile, 0, kernel)
    kernel.run(require_tokens=(tile.completion_token,))

    # For a 2x2x2 bf16 tile: A 2x2x2 = 8 bytes, B 2x2x2 = 8 bytes, C 2x2x2 = 8 bytes.
    assert array.local_sram_read_bytes == 16
    assert array.local_sram_write_bytes == 8
    assert array.rf_read_bytes == 16
    assert array.rf_write_bytes == 8


def test_vector_pipeline_reports_local_sram_and_rf_traffic() -> None:
    instruction = VectorInstruction(
        "traffic.vadd",
        "vadd",
        4,
        ("in1", "in2"),
        ("out",),
        latency_cycles=1,
        ii_cycles=1,
    )
    kernel = EventKernel()
    pipeline = VectorPipeline(cycle_ps=1, queue_depth=1, element_bytes=2)
    kernel.register(pipeline)
    pipeline.try_accept(instruction, 0, kernel)
    kernel.run(require_tokens=(instruction.completion_token,))

    # 4 elements x 2 bytes: reads 2 x 8 = 16, writes 1 x 8 = 8.
    assert pipeline.local_sram_read_bytes == 16
    assert pipeline.local_sram_write_bytes == 8
    assert pipeline.rf_read_bytes == 16
    assert pipeline.rf_write_bytes == 8


def test_softmax_is_decomposed_with_cross_chunk_reductions() -> None:
    instructions = lower_softmax("softmax", rows=1, columns=6, chunk_size=4)
    opcodes = [instruction.opcode for instruction in instructions]
    assert opcodes == [
        "vmax",
        "vmax",
        "vreduce_max",
        "vfsub",
        "vexp",
        "vsum",
        "vfsub",
        "vexp",
        "vsum",
        "vreduce_sum",
        "vrecip",
        "vfmul",
        "vfmul",
    ]
    assert instructions[0].elements == 4
    assert instructions[1].elements == 2
    row_max = instructions[2].writes[0]
    assert row_max in instructions[3].reads and row_max in instructions[6].reads
