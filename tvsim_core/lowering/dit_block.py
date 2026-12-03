"""Lower a DiT block IR onto existing GEMM and vector primitives."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Sequence
from math import prod
from typing import Any

from tvsim_core.ir_generator.ir import OpIR, WorkloadIR
from tvsim_core.lowering.gemm import GemmOp, GemmTile, lower_gemm
from tvsim_core.lowering.blockwise_attention import build_blockwise_attention_plan
from tvsim_core.lowering.vector import (
    VectorInstruction,
    VectorOp,
    lower_softmax,
    lower_softmax_coarse,
    softmax_opcode_counts,
    layer_norm_opcode_counts,
    gelu_opcode_counts,
    lower_vector,
    lower_vector_coarse,
)
from tvsim_core.lowering.task_memory import (
    OperatorTaskMemorySchedule,
    build_gemm_task_memory_schedule,
    build_vector_task_memory_schedule,
)
from tvsim_core.lowering.task_stream import GemmTaskStream, TaskStreamSource, VectorTaskStream
from tvsim_core.memory.interface import MemorySpace, MemoryTransfer, TrafficClass
from tvsim_core.ir_generator.tiny_dit import DTYPE_BYTES


@dataclass(frozen=True)
class LoweringConfig:
    """Hardware parameters required to lower a WorkloadIR onto tiles/vectors."""

    tile_m: int
    tile_n: int
    tile_k: int
    vector_chunk: int
    element_bytes: int
    gemm_element_bytes: int = 0
    static_weight_element_bytes: int = 0
    attention_element_bytes: int = 0
    aggregate_folds: bool = False
    coarse_vector: bool = False
    coarse_gemm: bool = False
    coarse_partitions: int = 1
    memory_timing_mode: str = "operator_envelope"
    tile_buffer_slots: int = 2
    attention_mode: str = "materialized"
    shared_lpddr5_2d: bool = False
    stage_through_sram: bool = True
    sram_capacity_bytes: int = 0
    q_block_size: int = 0
    kv_block_size: int = 0
    double_buffer_factor: float = 0.0
    # Local SRAM (per-core scratchpad). Defaults match modeled_asic_3d.json.
    local_sram_capacity_bytes: int = 128 * 1024
    local_sram_banks: int = 4
    local_sram_interleave_bytes: int = 16384
    local_sram_latency_ps: int = 1_000
    # Cluster weight buffer (dedicated per-cluster weight landing SRAM).
    # capacity=0 disables the weight-buffer path (weights fall back to global SRAM).
    cluster_weight_buffer_capacity_bytes: int = 0
    cluster_weight_buffer_banks: int = 4
    cluster_weight_buffer_interleave_bytes: int = 16384
    # When True, HB-WMEM weights feed local SRAM directly,
    # bypassing both global SRAM and the cluster weight buffer.
    hb_wmem_direct_to_local_sram: bool = False
    # Register file (per-core).  Capacity must hold at least one full tile
    # operand; 64 registers x 2048 bits = 16 KB.
    rf_num_registers: int = 64
    rf_register_bits: int = 2048
    rf_read_ports: int = 2
    rf_write_ports: int = 1
    # Vector pipeline max in-flight instructions.
    vector_max_in_flight: int = 4

    def __post_init__(self) -> None:
        if self.gemm_element_bytes <= 0:
            object.__setattr__(self, "gemm_element_bytes", self.element_bytes)
        if self.static_weight_element_bytes <= 0:
            object.__setattr__(self, "static_weight_element_bytes", self.gemm_element_bytes)
        if self.attention_element_bytes <= 0:
            object.__setattr__(self, "attention_element_bytes", self.gemm_element_bytes)
        if min(
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.vector_chunk,
            self.element_bytes,
            self.coarse_partitions,
            self.tile_buffer_slots,
        ) <= 0:
            raise ValueError("lowering parameters must be positive")
        if self.memory_timing_mode not in {"operator_envelope", "tile_events"}:
            raise ValueError(
                "memory_timing_mode must be operator_envelope or tile_events"
            )
        if self.memory_timing_mode == "tile_events" and (
            self.coarse_gemm or self.coarse_vector or self.aggregate_folds
        ):
            raise ValueError(
                "tile_events requires uncompressed GEMM folds and vector chunks"
            )
        if min(
            self.local_sram_capacity_bytes,
            self.local_sram_banks,
            self.local_sram_interleave_bytes,
        ) <= 0:
            raise ValueError("local SRAM parameters must be positive")
        if self.attention_mode not in (
            "materialized",
            "fused_tiled",
            "fused_tiled_capacity",
        ):
            raise ValueError(
                f"attention_mode must be 'materialized', 'fused_tiled', or 'fused_tiled_capacity', got {self.attention_mode!r}"
            )
        if self.attention_mode == "fused_tiled_capacity":
            if self.sram_capacity_bytes <= 0:
                raise ValueError("fused_tiled_capacity requires sram_capacity_bytes > 0")
            if self.q_block_size <= 0:
                object.__setattr__(self, "q_block_size", self.tile_m)
            if self.kv_block_size <= 0:
                object.__setattr__(self, "kv_block_size", self.tile_n)


def _normalize_lowering_config(config: Any) -> LoweringConfig:
    """Accept a LoweringConfig or any object exposing lowering attributes."""

    if isinstance(config, LoweringConfig):
        return config
    required = ("tile_m", "tile_n", "tile_k", "vector_chunk", "element_bytes")
    try:
        return LoweringConfig(
            tile_m=int(config.tile_m),
            tile_n=int(config.tile_n),
            tile_k=int(config.tile_k),
            vector_chunk=int(config.vector_chunk),
            element_bytes=int(config.element_bytes),
            gemm_element_bytes=int(getattr(config, "gemm_element_bytes", 0)),
            static_weight_element_bytes=int(getattr(config, "static_weight_element_bytes", 0)),
            attention_element_bytes=int(getattr(config, "attention_element_bytes", 0)),
            aggregate_folds=getattr(config, "aggregate_folds", False),
            coarse_vector=getattr(config, "coarse_vector", False),
            coarse_gemm=getattr(config, "coarse_gemm", False),
            coarse_partitions=int(getattr(config, "coarse_partitions", 1)),
            memory_timing_mode=str(
                getattr(config, "memory_timing_mode", "operator_envelope")
            ),
            tile_buffer_slots=int(getattr(config, "tile_buffer_slots", 2)),
            attention_mode=getattr(config, "attention_mode", "materialized"),
            shared_lpddr5_2d=getattr(config, "shared_lpddr5_2d", False),
            stage_through_sram=getattr(config, "stage_through_sram", True),
        )
    except AttributeError as error:
        missing = [name for name in required if not hasattr(config, name)]
        raise ValueError(
            f"lowering config missing attributes {missing}; got {type(config).__name__}"
        ) from error


@dataclass(frozen=True)
class LoweredOperator:
    op_id: str
    kind: str
    tasks: Sequence[GemmTile | VectorInstruction]
    dependencies: tuple[str, ...]
    memory_transfers: tuple[MemoryTransfer, ...]
    macs: int = 0
    vector_elements: int = 0
    vector_opcode_counts: dict[str, int] = field(default_factory=dict)
    task_memory_schedule: OperatorTaskMemorySchedule | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    task_stream: TaskStreamSource | None = None

    @property
    def memory_bytes(self) -> int:
        return sum(transfer.size_bytes for transfer in self.memory_transfers)


@dataclass(frozen=True)
class LoweredDiTBlock:
    block_index: int
    operators: tuple[LoweredOperator, ...]

    @property
    def gemm_macs(self) -> int:
        return sum(item.macs for item in self.operators)

    @property
    def vector_elements(self) -> int:
        return sum(item.vector_elements for item in self.operators)

    @property
    def gemm_memory_bytes(self) -> int:
        return sum(
            item.memory_bytes
            for item in self.operators
            if item.kind in {"gemm", "attention"}
        )

    @property
    def vector_memory_bytes(self) -> int:
        return sum(item.memory_bytes for item in self.operators if item.kind == "vector")

    @property
    def memory_bytes(self) -> int:
        return self.gemm_memory_bytes + self.vector_memory_bytes

    @property
    def memory_transfers(self) -> tuple[MemoryTransfer, ...]:
        return tuple(
            transfer
            for operator in self.operators
            for transfer in operator.memory_transfers
        )


def _tensor_map(workload: WorkloadIR) -> dict[str, Any]:
    return {tensor.tensor_id: tensor for tensor in workload.tensors}


def validate_dit_block(workload: WorkloadIR, *, element_bytes: int | None = None) -> int:
    """Validate tensor dtype and all operator input/output shape contracts.

    Returns the element byte width so callers can use it consistently.
    """

    tensors = _tensor_map(workload)
    dtype = workload.metadata.get("dtype")
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported DiT dtype: {dtype}")
    if any(tensor.dtype != dtype for tensor in workload.tensors):
        raise ValueError("all tensors in a DiT block must use the declared dtype")
    if element_bytes is None:
        element_bytes = DTYPE_BYTES[dtype]

    for op in workload.ops:
        if op.kind == "gemm":
            m, n, k = (int(op.attrs[key]) for key in ("m", "n", "k"))
            batch = int(op.attrs.get("batch", 1))
            output_elements = sum(prod(tensors[name].shape) for name in op.outputs)
            if min(m, n, k, batch) <= 0 or output_elements != batch * m * n:
                raise ValueError(f"{op.op_id} has inconsistent GEMM output shape")
            input_elements = [prod(tensors[name].shape) for name in op.inputs]
            if len(input_elements) == 1:
                if input_elements[0] != batch * m * k:
                    raise ValueError(f"{op.op_id} has inconsistent activation shape")
            elif len(input_elements) == 2:
                expected = sorted((batch * m * k, batch * k * n))
                if sorted(input_elements) != expected:
                    raise ValueError(f"{op.op_id} has inconsistent batched GEMM inputs")
            else:
                raise ValueError(f"{op.op_id} must have one or two activation inputs")
        elif op.kind in {"vector", "softmax"}:
            elements = sum(prod(tensors[name].shape) for name in op.outputs)
            declared = (
                int(op.attrs["rows"]) * int(op.attrs["columns"])
                if op.kind == "softmax"
                else int(op.attrs["elements"])
            )
            if elements != declared:
                raise ValueError(f"{op.op_id} has inconsistent vector output shape")
        else:
            raise ValueError(f"unsupported DiT operator kind: {op.kind}")

    return element_bytes


def _capacity_constrained_qk_traffic(
    seq_len, kv_len, num_heads, head_dim, element_bytes,
    sram_capacity_bytes, q_block_size, kv_block_size, double_buffer_factor,
) -> tuple[MemoryTransfer, ...]:
    from tvsim_core.lowering.attention_capacity import compute_capacity_constrained_traffic

    ct = compute_capacity_constrained_traffic(
        seq_len=seq_len, kv_len=kv_len, num_heads=num_heads, head_dim=head_dim,
        element_bytes=element_bytes, q_block_size=q_block_size, kv_block_size=kv_block_size,
        sram_capacity_bytes=sram_capacity_bytes, double_buffer_factor=double_buffer_factor,
    )
    transfers = [
        MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, ct.q_read_bytes),
        MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, ct.k_read_bytes),
    ]
    if ct.spill_bytes > 0:
        transfers.append(
            MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, ct.spill_bytes, is_write=True)
        )
    return tuple(transfers)


def _capacity_constrained_pv_traffic(
    seq_len, kv_len, num_heads, head_dim, element_bytes,
    sram_capacity_bytes, q_block_size, kv_block_size, double_buffer_factor,
) -> tuple[MemoryTransfer, ...]:
    from tvsim_core.lowering.attention_capacity import compute_capacity_constrained_traffic

    ct = compute_capacity_constrained_traffic(
        seq_len=seq_len, kv_len=kv_len, num_heads=num_heads, head_dim=head_dim,
        element_bytes=element_bytes, q_block_size=q_block_size, kv_block_size=kv_block_size,
        sram_capacity_bytes=sram_capacity_bytes, double_buffer_factor=double_buffer_factor,
    )
    transfers = [
        MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, ct.v_read_bytes),
        MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.OUTPUT, ct.o_write_bytes, is_write=True),
    ]
    # Spill already attributed in QK; PV doesn't double-count.
    return tuple(transfers)


def _gemm_memory_transfers(
    op: OpIR,
    element_bytes: int,
    *,
    gemm_element_bytes: int | None = None,
    static_weight_element_bytes: int | None = None,
    attention_element_bytes: int | None = None,
    attention_mode: str = "materialized",
    shared_lpddr5_2d: bool = False,
    sram_capacity_bytes: int = 0,
    q_block_size: int = 0,
    kv_block_size: int = 0,
    double_buffer_factor: float = 0.0,
) -> tuple[MemoryTransfer, ...]:
    m, n, k = (int(op.attrs[key]) for key in ("m", "n", "k"))
    batch = int(op.attrs.get("batch", 1))
    role = op.attrs.get("attention_role")
    gemm_bytes = gemm_element_bytes or element_bytes
    weight_bytes = static_weight_element_bytes or gemm_bytes
    attention_bytes = attention_element_bytes or gemm_bytes

    weight_space = MemorySpace.LPDDR5 if shared_lpddr5_2d else MemorySpace.HB_WMEM

    if attention_mode in ("fused_tiled", "fused_tiled_capacity") and role == "qk":
        if attention_mode == "fused_tiled_capacity":
            traffic = _capacity_constrained_qk_traffic(
                seq_len=m, kv_len=n, num_heads=batch, head_dim=k,
                element_bytes=attention_bytes,
                sram_capacity_bytes=sram_capacity_bytes,
                q_block_size=q_block_size or m,
                kv_block_size=kv_block_size or n,
                double_buffer_factor=double_buffer_factor,
            )
            return traffic
        # Ideal fused QK: Q and K read from off-chip; scores stay in SRAM (no write).
        return (
            MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, batch * m * k * attention_bytes),
            MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, batch * k * n * attention_bytes),
        )

    if attention_mode in ("fused_tiled", "fused_tiled_capacity") and role == "pv":
        if attention_mode == "fused_tiled_capacity":
            traffic = _capacity_constrained_pv_traffic(
                seq_len=m, kv_len=k, num_heads=batch, head_dim=n,
                element_bytes=attention_bytes,
                sram_capacity_bytes=sram_capacity_bytes,
                q_block_size=q_block_size or m,
                kv_block_size=kv_block_size or k,
                double_buffer_factor=double_buffer_factor,
            )
            return traffic
        # Ideal fused PV: P is in SRAM (no read); V read from off-chip; O written to off-chip.
        return (
            MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.ACTIVATION, batch * k * n * attention_bytes),
            MemoryTransfer(MemorySpace.LPDDR5, TrafficClass.OUTPUT, batch * m * n * element_bytes, is_write=True),
        )

    transfers = [
        MemoryTransfer(
            MemorySpace.LPDDR5,
            TrafficClass.ACTIVATION,
            batch * m * k * (attention_bytes if role else gemm_bytes),
        )
    ]
    if len(op.inputs) == 1:
        # Static projection/FFN weights are shared by all batch/head tiles.
        transfers.append(
            MemoryTransfer(
                weight_space,
                TrafficClass.STATIC_WEIGHT,
                k * n * weight_bytes,
            )
        )
    else:
        # Attention QK/PV B operands are runtime tensors, not static weights.
        transfers.append(
            MemoryTransfer(
                MemorySpace.LPDDR5,
                TrafficClass.ACTIVATION,
                batch * k * n * (attention_bytes if role else gemm_bytes),
            )
        )
    transfers.append(
        MemoryTransfer(
            MemorySpace.LPDDR5,
            TrafficClass.OUTPUT,
            batch * m * n * element_bytes,
            is_write=True,
        )
    )
    return tuple(transfers)


def _vector_memory_transfers(
    op: OpIR,
    element_bytes: int,
    *,
    attention_mode: str = "materialized",
) -> tuple[MemoryTransfer, ...]:
    if (
        attention_mode in {"fused_tiled", "fused_tiled_capacity"}
        and op.attrs.get("attention_role") == "softmax"
    ):
        # Fused softmax operates on SRAM-resident scores; no off-chip traffic.
        return ()

    output_elements = (
        int(op.attrs["rows"]) * int(op.attrs["columns"])
        if op.kind == "softmax"
        else int(op.attrs["elements"])
    )
    input_bytes = int(op.attrs.get("input_count", 1)) * output_elements * element_bytes
    transfers = []
    if input_bytes:
        transfers.append(
            MemoryTransfer(
                MemorySpace.LPDDR5,
                TrafficClass.ACTIVATION,
                input_bytes,
            )
        )
    transfers.append(
        MemoryTransfer(
            MemorySpace.LPDDR5,
            TrafficClass.OUTPUT,
            output_elements * element_bytes,
            is_write=True,
        )
    )
    return tuple(transfers)


def lower_dit_block(
    workload: WorkloadIR,
    config: LoweringConfig | Any,
    *,
    id_prefix: str = "",
) -> LoweredDiTBlock:
    lowering = _normalize_lowering_config(config)
    element_bytes = validate_dit_block(workload, element_bytes=lowering.element_bytes)
    lowered: list[LoweredOperator] = []
    fused_triplets: dict[str, tuple[OpIR, OpIR, OpIR]] = {}
    fused_aliases: dict[str, str] = {}
    if (
        lowering.memory_timing_mode == "tile_events"
        and lowering.attention_mode in {"fused_tiled", "fused_tiled_capacity"}
    ):
        for index in range(len(workload.ops) - 2):
            qk_op, softmax_op, pv_op = workload.ops[index : index + 3]
            if (
                qk_op.kind == "gemm"
                and qk_op.attrs.get("attention_role") == "qk"
                and softmax_op.kind == "softmax"
                and softmax_op.attrs.get("attention_role") == "softmax"
                and pv_op.kind == "gemm"
                and pv_op.attrs.get("attention_role") == "pv"
                and softmax_op.inputs == qk_op.outputs
                and pv_op.inputs[0] == softmax_op.outputs[0]
            ):
                fused_triplets[pv_op.op_id] = (qk_op, softmax_op, pv_op)
                fused_aliases[qk_op.op_id] = pv_op.op_id
                fused_aliases[softmax_op.op_id] = pv_op.op_id

    def runtime_dependencies(op: OpIR, *, internal: set[str] | None = None) -> tuple[str, ...]:
        internal = internal or set()
        return tuple(
            dict.fromkeys(
                f"{id_prefix}{fused_aliases.get(dep, dep)}"
                for dep in op.deps
                if dep not in internal
            )
        )

    for op in workload.ops:
        if op.op_id in fused_aliases:
            continue
        runtime_id = f"{id_prefix}{op.op_id}"
        if op.op_id in fused_triplets:
            qk_op, softmax_op, pv_op = fused_triplets[op.op_id]
            plan = build_blockwise_attention_plan(
                qk_op,
                softmax_op,
                pv_op,
                runtime_op_id=runtime_id,
                tile_m=lowering.tile_m,
                tile_n=lowering.tile_n,
                tile_k=lowering.tile_k,
                vector_chunk=lowering.vector_chunk,
                q_block_size=lowering.q_block_size or lowering.tile_m,
                kv_block_size=lowering.kv_block_size or lowering.tile_n,
                attention_element_bytes=lowering.attention_element_bytes,
                output_element_bytes=element_bytes,
                local_sram_capacity_bytes=lowering.local_sram_capacity_bytes,
            )
            source_ids = {qk_op.op_id, softmax_op.op_id, pv_op.op_id}
            source_dependencies = tuple(
                dict.fromkeys(
                    dep
                    for source_op in (qk_op, softmax_op, pv_op)
                    for dep in source_op.deps
                    if dep not in source_ids
                )
            )
            lowered.append(
                LoweredOperator(
                    runtime_id,
                    "attention",
                    plan.tasks,
                    tuple(f"{id_prefix}{dep}" for dep in source_dependencies),
                    plan.memory_transfers,
                    macs=plan.macs,
                    vector_elements=plan.vector_elements,
                    vector_opcode_counts=plan.vector_opcode_counts,
                    task_memory_schedule=plan.task_memory_schedule,
                    metadata={
                        "schedule": "blockwise_online_softmax",
                        "source_op_ids": tuple(
                            f"{id_prefix}{source.op_id}"
                            for source in (qk_op, softmax_op, pv_op)
                        ),
                        "q_blocks": plan.q_blocks,
                        "kv_blocks": plan.kv_blocks,
                        "block_working_set_bytes": plan.block_working_set_bytes,
                        "materialized_score_buffer": False,
                        "materialized_probability_buffer": False,
                    },
                    task_stream=plan.task_stream,
                )
            )
            continue
        if op.kind == "gemm":
            if lowering.memory_timing_mode == "tile_events":
                stream = GemmTaskStream(
                    op,
                    runtime_op_id=runtime_id,
                    tile_m=lowering.tile_m,
                    tile_n=lowering.tile_n,
                    tile_k=lowering.tile_k,
                    output_element_bytes=element_bytes,
                    gemm_element_bytes=lowering.gemm_element_bytes,
                    static_weight_element_bytes=lowering.static_weight_element_bytes,
                    attention_element_bytes=lowering.attention_element_bytes,
                    attention_mode=lowering.attention_mode,
                )
                batch = int(op.attrs.get("batch", 1))
                lowered.append(
                    LoweredOperator(
                        runtime_id,
                        "gemm",
                        stream.tasks,
                        runtime_dependencies(op),
                        _gemm_memory_transfers(
                            op,
                            element_bytes,
                            gemm_element_bytes=lowering.gemm_element_bytes,
                            static_weight_element_bytes=lowering.static_weight_element_bytes,
                            attention_element_bytes=lowering.attention_element_bytes,
                            attention_mode=lowering.attention_mode,
                            shared_lpddr5_2d=lowering.shared_lpddr5_2d,
                            sram_capacity_bytes=lowering.sram_capacity_bytes,
                            q_block_size=lowering.q_block_size,
                            kv_block_size=lowering.kv_block_size,
                            double_buffer_factor=lowering.double_buffer_factor,
                        ),
                        macs=batch
                        * int(op.attrs["m"])
                        * int(op.attrs["n"])
                        * int(op.attrs["k"]),
                        vector_opcode_counts=(
                            {
                                "vquant": batch
                                * (
                                    int(op.attrs["m"]) * int(op.attrs["k"])
                                    + (
                                        int(op.attrs["k"]) * int(op.attrs["n"])
                                        if len(op.inputs) > 1
                                        else 0
                                    )
                                )
                            }
                            if op.attrs.get("compute_dtype") == "int8"
                            else {}
                        ),
                        task_memory_schedule=OperatorTaskMemorySchedule(
                            stream.buffers, stream.schedules
                        ),
                        metadata={
                            "task_generation": "bounded_output_tile_stream",
                            "task_count": stream.task_count,
                        },
                        task_stream=stream,
                    )
                )
                continue
            batch = int(op.attrs.get("batch", 1))
            tasks: list[GemmTile] = []
            for batch_index in range(batch):
                tiled_id = runtime_id if batch == 1 else f"{runtime_id}.h{batch_index}"
                batch_tiles = lower_gemm(
                    GemmOp(
                        tiled_id,
                        int(op.attrs["m"]),
                        int(op.attrs["n"]),
                        int(op.attrs["k"]),
                        lowering.tile_m,
                        lowering.tile_n,
                        lowering.tile_k,
                    ),
                    aggregate_folds=lowering.aggregate_folds,
                    coarse=lowering.coarse_gemm,
                    coarse_partitions=lowering.coarse_partitions,
                )
                tasks.extend(
                    replace(tile, parent_op=runtime_id, batch_index=batch_index)
                    for tile in batch_tiles
                )
            lowered.append(
                LoweredOperator(
                    runtime_id,
                    "gemm",
                    tuple(tasks),
                    runtime_dependencies(op),
                    _gemm_memory_transfers(
                        op, element_bytes,
                        gemm_element_bytes=lowering.gemm_element_bytes,
                        static_weight_element_bytes=lowering.static_weight_element_bytes,
                        attention_element_bytes=lowering.attention_element_bytes,
                        attention_mode=lowering.attention_mode,
                        shared_lpddr5_2d=lowering.shared_lpddr5_2d,
                        sram_capacity_bytes=lowering.sram_capacity_bytes,
                        q_block_size=lowering.q_block_size,
                        kv_block_size=lowering.kv_block_size,
                        double_buffer_factor=lowering.double_buffer_factor,
                    ),
                    macs=sum(tile.macs for tile in tasks),
                    vector_opcode_counts=(
                        {
                            "vquant": batch
                            * (
                                int(op.attrs["m"]) * int(op.attrs["k"])
                                + (
                                    int(op.attrs["k"]) * int(op.attrs["n"])
                                    if len(op.inputs) > 1
                                    else 0
                                )
                            )
                        }
                        if op.attrs.get("compute_dtype") == "int8"
                        else {}
                    ),
                    task_memory_schedule=build_gemm_task_memory_schedule(
                        op,
                        tasks,
                        output_element_bytes=element_bytes,
                        gemm_element_bytes=lowering.gemm_element_bytes,
                        static_weight_element_bytes=lowering.static_weight_element_bytes,
                        attention_element_bytes=lowering.attention_element_bytes,
                        attention_mode=lowering.attention_mode,
                    ),
                )
            )
            continue

        if op.kind == "softmax":
            rows = int(op.attrs["rows"])
            cols = int(op.attrs["columns"])
            if lowering.coarse_vector:
                instructions = lower_softmax_coarse(
                    runtime_id,
                    rows,
                    cols,
                    lowering.vector_chunk,
                    partitions=lowering.coarse_partitions,
                )
            else:
                instructions = lower_softmax(runtime_id, rows, cols, lowering.vector_chunk)
            opcode_counts = softmax_opcode_counts(rows, cols, lowering.vector_chunk)
        else:
            if lowering.memory_timing_mode == "tile_events":
                stream = VectorTaskStream(
                    op,
                    runtime_op_id=runtime_id,
                    chunk_size=lowering.vector_chunk,
                    element_bytes=element_bytes,
                    attention_mode=lowering.attention_mode,
                )
                operation = str(op.attrs["operation"])
                elems = int(op.attrs["elements"])
                if operation == "layer_norm":
                    opcode_counts = layer_norm_opcode_counts(elems)
                elif operation == "gelu":
                    opcode_counts = gelu_opcode_counts(elems)
                else:
                    opcode_counts = {operation: elems}
                lowered.append(
                    LoweredOperator(
                        runtime_id,
                        "vector",
                        stream.tasks,
                        runtime_dependencies(op),
                        _vector_memory_transfers(
                            op,
                            element_bytes,
                            attention_mode=lowering.attention_mode,
                        ),
                        vector_elements=elems,
                        vector_opcode_counts=opcode_counts,
                        task_memory_schedule=OperatorTaskMemorySchedule(
                            stream.buffers, stream.schedules
                        ),
                        metadata={
                            "task_generation": "bounded_vector_chunk_stream",
                            "task_count": stream.task_count,
                        },
                        task_stream=stream,
                    )
                )
                continue
            vector_op = VectorOp(
                runtime_id,
                int(op.attrs["elements"]),
                lowering.vector_chunk,
                (str(op.attrs["operation"]),),
                input_register=f"{runtime_id}.input",
                output_register=f"{runtime_id}.output",
                additional_input_registers=tuple(
                    f"{runtime_id}.input{index}"
                    for index in range(1, int(op.attrs.get("input_count", 1)))
                ),
            )
            if lowering.coarse_vector:
                instructions = lower_vector_coarse(
                    vector_op, partitions=lowering.coarse_partitions
                )
            else:
                instructions = lower_vector(vector_op)
            operation = str(op.attrs["operation"])
            elems = int(op.attrs["elements"])
            if operation == "layer_norm":
                opcode_counts = layer_norm_opcode_counts(elems)
            elif operation == "gelu":
                opcode_counts = gelu_opcode_counts(elems)
            else:
                opcode_counts = {operation: sum(i.elements for i in instructions)}
        lowered.append(
            LoweredOperator(
                runtime_id,
                "vector",
                tuple(instructions),
                runtime_dependencies(op),
                _vector_memory_transfers(op, element_bytes, attention_mode=lowering.attention_mode),
                vector_elements=sum(item.elements for item in instructions),
                vector_opcode_counts=opcode_counts,
                task_memory_schedule=build_vector_task_memory_schedule(
                    op,
                    runtime_id,
                    instructions,
                    element_bytes=element_bytes,
                    attention_mode=lowering.attention_mode,
                ),
            )
        )
    return LoweredDiTBlock(int(workload.metadata["block_index"]), tuple(lowered))
