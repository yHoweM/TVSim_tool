"""Lower vector operators into scoreboard-visible instructions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


Timing = tuple[int, int]  # (latency cycles, initiation interval cycles)


@dataclass(frozen=True)
class VectorInstruction:
    instruction_id: str
    opcode: str
    elements: int
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    latency_cycles: int
    ii_cycles: int
    chunk_index: int = 0
    depends_on: tuple[str, ...] = ()
    element_offset: int = 0

    def __post_init__(self) -> None:
        if not self.instruction_id or not self.opcode:
            raise ValueError("instruction_id and opcode must be non-empty")
        if self.elements <= 0:
            raise ValueError("elements must be positive")
        if self.latency_cycles <= 0 or self.ii_cycles <= 0:
            raise ValueError("latency and II must be positive")
        if not self.writes:
            raise ValueError("a vector instruction must write at least one register")

    @property
    def completion_token(self) -> str:
        return f"{self.instruction_id}.done"


@dataclass(frozen=True)
class VectorOp:
    op_id: str
    elements: int
    chunk_size: int
    operations: tuple[str, ...]
    input_register: str = "input"
    output_register: str = "output"
    additional_input_registers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.op_id or not self.operations:
            raise ValueError("op_id and operations must be non-empty")
        if self.elements <= 0 or self.chunk_size <= 0:
            raise ValueError("elements and chunk_size must be positive")


def _timing(opcode: str, timings: Mapping[str, Timing] | None) -> Timing:
    latency, ii = (timings or {}).get(opcode, (1, 1))
    if latency <= 0 or ii <= 0:
        raise ValueError(f"invalid timing for {opcode}: latency={latency}, II={ii}")
    return latency, ii


def lower_vector(
    op: VectorOp, timings: Mapping[str, Timing] | None = None
) -> tuple[VectorInstruction, ...]:
    """Lower an element-wise chain independently for every vector chunk."""

    instructions: list[VectorInstruction] = []
    for chunk_index, start in enumerate(range(0, op.elements, op.chunk_size)):
        elements = min(op.chunk_size, op.elements - start)
        sources = tuple(
            f"{register}.c{chunk_index}"
            for register in (op.input_register, *op.additional_input_registers)
        )
        source = sources[0]
        for stage, opcode in enumerate(op.operations):
            is_last = stage + 1 == len(op.operations)
            destination = (
                f"{op.output_register}.c{chunk_index}"
                if is_last
                else f"{op.op_id}.c{chunk_index}.s{stage}"
            )
            latency, ii = _timing(opcode, timings)
            instructions.append(
                VectorInstruction(
                    instruction_id=f"{op.op_id}.c{chunk_index}.{stage}.{opcode}",
                    opcode=opcode,
                    elements=elements,
                    reads=sources if stage == 0 else (source,),
                    writes=(destination,),
                    latency_cycles=latency,
                    ii_cycles=ii,
                    chunk_index=chunk_index,
                    element_offset=start,
                )
            )
            source = destination
    return tuple(instructions)


def lower_vector_chain(
    op_id: str,
    elements: int,
    chunk_size: int,
    operations: Sequence[str],
    timings: Mapping[str, Timing] | None = None,
) -> tuple[VectorInstruction, ...]:
    return lower_vector(
        VectorOp(op_id, elements, chunk_size, tuple(operations)), timings
    )


def lower_vector_coarse(
    op: VectorOp,
    timings: Mapping[str, Timing] | None = None,
    *,
    partitions: int = 1,
) -> tuple[VectorInstruction, ...]:
    """Lower an element-wise operator into bounded parallel macro instructions.

    Each partition represents a disjoint group of original vector chunks.  The
    aggregate service time and element count are preserved while independent
    partitions remain schedulable across cores.
    """

    if not op.op_id or not op.operations:
        raise ValueError("op_id and operations must be non-empty")
    if op.elements <= 0 or op.chunk_size <= 0 or partitions <= 0:
        raise ValueError("elements, chunk_size and partitions must be positive")
    num_chunks = (op.elements + op.chunk_size - 1) // op.chunk_size
    opcode = op.operations[-1]
    latency, ii = _timing(opcode, timings)
    group_count = min(partitions, num_chunks)
    base, remainder = divmod(num_chunks, group_count)
    instructions: list[VectorInstruction] = []
    chunk_start = 0
    for partition in range(group_count):
        chunk_count = base + (1 if partition < remainder else 0)
        element_start = chunk_start * op.chunk_size
        elements = min(op.elements - element_start, chunk_count * op.chunk_size)
        total_latency = max(1, chunk_count * latency * len(op.operations))
        instructions.append(VectorInstruction(
            instruction_id=f"{op.op_id}.coarse.p{partition}",
            opcode=opcode,
            elements=elements,
            reads=tuple(
                f"{register}.coarse.p{partition}"
                for register in (op.input_register, *op.additional_input_registers)
            ),
            writes=(f"{op.output_register}.coarse.p{partition}",),
            latency_cycles=total_latency,
            ii_cycles=ii,
            chunk_index=chunk_start,
            element_offset=element_start,
        ))
        chunk_start += chunk_count
    return tuple(instructions)


def lower_softmax(
    op_id: str,
    rows: int,
    columns: int,
    chunk_size: int,
    timings: Mapping[str, Timing] | None = None,
) -> tuple[VectorInstruction, ...]:
    """Decompose row-wise softmax into reductions and element-wise stages.

    Chunk maxima and sums are explicitly merged, making the cross-chunk
    dependencies visible to the scoreboard rather than hiding softmax behind
    one analytical latency.
    """

    if not op_id or min(rows, columns, chunk_size) <= 0:
        raise ValueError("softmax id and dimensions must be positive")

    result: list[VectorInstruction] = []
    for row in range(rows):
        chunks = [
            (chunk, start, min(chunk_size, columns - start))
            for chunk, start in enumerate(range(0, columns, chunk_size))
        ]
        max_registers: list[str] = []
        for chunk, start, elements in chunks:
            output = f"{op_id}.r{row}.c{chunk}.max"
            latency, ii = _timing("vmax", timings)
            result.append(
                VectorInstruction(
                    f"{op_id}.r{row}.c{chunk}.vmax",
                    "vmax",
                    elements,
                    (f"{op_id}.input.r{row}.c{chunk}",),
                    (output,),
                    latency,
                    ii,
                    chunk,
                    element_offset=row * columns + start,
                )
            )
            max_registers.append(output)

        if len(max_registers) == 1:
            row_max = max_registers[0]
        else:
            row_max = f"{op_id}.r{row}.max"
            latency, ii = _timing("vreduce_max", timings)
            result.append(
                VectorInstruction(
                    f"{op_id}.r{row}.vreduce_max",
                    "vreduce_max",
                    len(max_registers),
                    tuple(max_registers),
                    (row_max,),
                    latency,
                    ii,
                    element_offset=row * columns,
                )
            )

        sum_registers: list[str] = []
        exp_registers: list[str] = []
        for chunk, start, elements in chunks:
            shifted = f"{op_id}.r{row}.c{chunk}.shifted"
            exponent = f"{op_id}.r{row}.c{chunk}.exp"
            partial_sum = f"{op_id}.r{row}.c{chunk}.sum"
            for opcode, reads, output in (
                (
                    "vfsub",
                    (f"{op_id}.input.r{row}.c{chunk}", row_max),
                    shifted,
                ),
                ("vexp", (shifted,), exponent),
                ("vsum", (exponent,), partial_sum),
            ):
                latency, ii = _timing(opcode, timings)
                result.append(
                    VectorInstruction(
                        f"{op_id}.r{row}.c{chunk}.{opcode}",
                        opcode,
                        elements,
                        reads,
                        (output,),
                        latency,
                        ii,
                        chunk,
                        element_offset=row * columns + start,
                    )
                )
            exp_registers.append(exponent)
            sum_registers.append(partial_sum)

        if len(sum_registers) == 1:
            row_sum = sum_registers[0]
        else:
            row_sum = f"{op_id}.r{row}.sum"
            latency, ii = _timing("vreduce_sum", timings)
            result.append(
                VectorInstruction(
                    f"{op_id}.r{row}.vreduce_sum",
                    "vreduce_sum",
                    len(sum_registers),
                    tuple(sum_registers),
                    (row_sum,),
                    latency,
                    ii,
                    element_offset=row * columns,
                )
            )

        reciprocal = f"{op_id}.r{row}.reciprocal"
        latency, ii = _timing("vrecip", timings)
        result.append(
            VectorInstruction(
                f"{op_id}.r{row}.vrecip",
                "vrecip",
                1,
                (row_sum,),
                (reciprocal,),
                latency,
                ii,
                element_offset=row * columns,
            )
        )
        for (chunk, start, elements), exponent in zip(chunks, exp_registers):
            latency, ii = _timing("vfmul", timings)
            result.append(
                VectorInstruction(
                    f"{op_id}.r{row}.c{chunk}.vfmul",
                    "vfmul",
                    elements,
                    (exponent, reciprocal),
                    (f"{op_id}.output.r{row}.c{chunk}",),
                    latency,
                    ii,
                    chunk,
                    element_offset=row * columns + start,
                )
            )
    return tuple(result)


def lower_softmax_coarse(
    op_id: str,
    rows: int,
    columns: int,
    chunk_size: int,
    timings: Mapping[str, Timing] | None = None,
    *,
    partitions: int = 1,
) -> tuple[VectorInstruction, ...]:
    """Lower softmax into bounded macro instructions over independent rows.

    The latency equals the number of fine-grain instructions produced by
    lower_softmax, preserving the total serialized vector/reduction work.
    """

    if not op_id or min(rows, columns, chunk_size, partitions) <= 0:
        raise ValueError("softmax id and dimensions must be positive")
    # Approximate serialized cost: each row needs one max per chunk, reductions,
    # three element-wise stages, one reciprocal, and one multiply per chunk.
    chunks_per_row = (columns + chunk_size - 1) // chunk_size
    stages = (
        chunks_per_row  # vmax
        + max(1, chunks_per_row - 1)  # vreduce_max
        + 3 * chunks_per_row  # vfsub, vexp, vsum
        + max(1, chunks_per_row - 1)  # vreduce_sum
        + 1  # vrecip
        + chunks_per_row  # vfmul
    )
    latency, ii = _timing("softmax", timings)
    group_count = min(partitions, rows)
    base, remainder = divmod(rows, group_count)
    instructions: list[VectorInstruction] = []
    row_start = 0
    for partition in range(group_count):
        row_count = base + (1 if partition < remainder else 0)
        total_latency = max(1, row_count * stages * latency)
        instructions.append(VectorInstruction(
            instruction_id=f"{op_id}.coarse.p{partition}",
            opcode="softmax",
            elements=row_count * columns,
            reads=(f"{op_id}.input.coarse.p{partition}",),
            writes=(f"{op_id}.output.coarse.p{partition}",),
            latency_cycles=total_latency,
            ii_cycles=ii,
            chunk_index=row_start,
            element_offset=row_start * columns,
        ))
        row_start += row_count
    return tuple(instructions)


def softmax_opcode_counts(rows: int, columns: int, chunk_size: int) -> dict[str, int]:
    """Analytic per-opcode element counts matching lower_softmax, without instantiating.

    Mirrors lower_softmax's decomposition: per row, one vmax/vfsub/vexp/vsum/vfmul
    per chunk, one vreduce_max/vreduce_sum (when >1 chunk), one vrecip.
    Element accounting:
      - vmax/vfsub/vexp/vsum/vfmul: chunk elements each
      - vreduce_max/vreduce_sum:    number of chunk registers (not data elements)
      - vrecip:                     1 (scalar per row)
    """
    if min(rows, columns, chunk_size) <= 0:
        return {}
    chunks_per_row = (columns + chunk_size - 1) // chunk_size
    counts: dict[str, int] = {}
    # Per-chunk element-wise ops touch min(chunk, remaining) elements.
    full_chunks = columns // chunk_size
    tail = columns - full_chunks * chunk_size
    per_chunk_elems = full_chunks * chunk_size + (tail if tail else 0)
    # vmax/vfsub/vexp/vsum/vfmul: each chunk contributes its elements, across all rows
    for op in ("vmax", "vfsub", "vexp", "vsum", "vfmul"):
        counts[op] = rows * per_chunk_elems
    # Reductions: one per row touching chunks_per_row registers (only if >1 chunk)
    if chunks_per_row > 1:
        counts["vreduce_max"] = rows * chunks_per_row
        counts["vreduce_sum"] = rows * chunks_per_row
    # vrecip: one element per row
    counts["vrecip"] = rows
    return counts


def layer_norm_opcode_counts(elements: int) -> dict[str, int]:
    """Per-opcode element counts for layer_norm (mean/var/normalize/affine).

    Decomposition per output element (element-wise ops run on ``elements`` values;
    the two reductions process ``elements`` input values total):
      mean = vsum(x) / N            → vsum(elements), vdiv(elements)
      var  = vsum((x-mean)^2) / N   → vfsub(elements), vfmul(elements), vsum(elements), vdiv(elements)
      norm = (x-mean) / sqrt(var+eps)→ vadd(elements), vrsqrt(elements), vfsub(elements), vfmul(elements)
      out  = gamma*norm + beta       → vfmul(elements), vadd(elements)
    """
    return {
        "vsum": 2 * elements,
        "vdiv": 2 * elements,
        "vfsub": 2 * elements,
        "vfmul": 3 * elements,
        "vadd": 2 * elements,
        "vrsqrt": elements,
    }


def gelu_opcode_counts(elements: int) -> dict[str, int]:
    """Per-opcode element counts for GELU (tanh approximation).

    Decomposition per output element:
      t0 = 0.044715 * x * x * x     → vfmul ×3
      t1 = x + t0                   → vadd
      t2 = sqrt(2/pi) * t1          → vfmul
      e1 = exp(t2), e2 = exp(-t2)   → vexp ×2
      t3 = (e1 - e2) / (e1 + e2)   → vsub, vadd, vdiv
      out = 0.5 * x * (1 + t3)      → vadd, vfmul ×2
    """
    return {
        "vfmul": 4 * elements,
        "vadd": 2 * elements,
        "vsub": elements,
        "vexp": 2 * elements,
        "vdiv": elements,
    }
