"""Event-driven dispatcher for Qwen3 decoder-layer IR on the 3D-DRAM platform.

Scope: ONE decoder layer (prefill with T tokens, or one decode step with a
growing context), executed through the event kernel against the tiered
3D-DRAM Ramulator backend.  This is the minimal real LLM event path; it is
not a full-model (36/40-layer) run.

Data placement contract (static; the placement *policy* is follow-up paper
work and intentionally not decided here):

- Static GEMM weights (q/k/v/o_proj, ffn_gate/up/down) live in DRAM3D,
  allocated in canonical layer order starting at die 0 (FP8, k*n bytes per
  op).  Prefill and decode read the same addresses.
- The KV cache lives in DRAM3D starting at die 2: per layer a K region
  followed by a V region, each ``max_context * kv_dim`` bytes.  ``kv_append``
  writes the current token(s); decode attention (``causal=False``) reads the
  physical n_kv-head footprint ``context * kv_dim`` per K and per V from
  die 2.  Prefill attention is causal and reads K/V produced on-chip this
  layer, so its physical DRAM3D KV read is zero — matching the oracle.
- Activations stage through the GLOBAL_SRAM memory-system backend: every op
  reads its input tensors from and writes its output tensors to GLOBAL_SRAM
  at their physical (non-GQA-expanded) sizes.  On the PD-separated profile
  (stage P-C) activation staging instead fans out over the per-core
  scratchpad array (CORE_SCRATCHPAD space), weights are partitioned per
  core over the vertical-bundle DRAM backend, KV blocks are hosted per
  sequence on bundle (layer + seq) % cores, and next-layer weights are
  prefetched during the current layer's compute in loop drivers.

MAC accounting follows the per-op IR contract (the explicit ``macs`` attr for
attention, ``batch*m*n*k`` otherwise), identical to
``tvsim_core.ir_generator.qwen3.calculate_ir_stats``.  Lowered tiles drive timing
only: ``coarse``/``aggregate_folds`` modes preserve dense-GEMM MAC totals but
not the causal triangle, so the op contract is the authoritative MAC source.
For causal attention the tile stream is additionally block-causal filtered
(tiles fully above the diagonal are not issued), keeping coarse-mode timing
roughly causal-aware without claiming per-tile MAC fidelity.

Event-count control: ``coarse_gemm`` collapses each (head-)GEMM into
``coarse_partitions`` macro tiles (PEArray charges 3 phase events per tile
regardless of macro size); ``coarse_vector``/``lower_softmax_coarse`` bound
vector/softmax instructions to ``coarse_partitions`` per op.  A full-size
Qwen3-8B single-layer prefill run is then O(10^5) DRAM-transaction events +
O(10^3) compute events and finishes in seconds.  The tiny profile uses the
fine per-tile/per-chunk path for granular checking.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from tvsim_core.arch.d_engine import DEngineTask
from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.engine.event import Accepted, Retry
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.inputs import load_hardware_config
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.ir_generator.qwen3 import (
    DTYPE_BYTES,
    Qwen3Config,
    build_qwen3_decode_step,
    build_qwen3_prefill,
)
from tvsim_core.lowering.gemm import GemmOp, GemmTile, lower_gemm, lower_gemm_k_partition
from tvsim_core.lowering.vector import (
    VectorOp,
    lower_softmax,
    lower_softmax_coarse,
    lower_vector_chain,
    lower_vector_coarse,
)
from tvsim_core.memory.dram3d import DRAM3D_DIE_CAPACITY_BYTES
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.interface import MemoryRequest, MemorySpace
from tvsim_core.memory.router import MemoryRouter
from tvsim_core.memory.tree_reduce import TreeReduceConfig, TreeReduceEngine, TreeReduceTask


WEIGHT_BASE_DIE = 0
KV_BASE_DIE = 2

_STATIC_GEMM_ORDER = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)


@dataclass(frozen=True)
class LLMExecutionConfig:
    """Hardware selection and event-granularity knobs for LLM dispatch.

    ``coarse_partitions=0`` resolves to the core count of the selected
    hardware profile.  The fine mode (all coarse/aggregate flags off) emits
    per-tile GEMM events and per-chunk vector instructions and is intended
    for the tiny profile only.
    """

    hardware: str = "dram3d_stack"
    tile_m: int = 0  # 0 -> PE array rows
    tile_n: int = 0  # 0 -> PE array cols
    tile_k: int = 0  # 0 -> PE array cols
    vector_chunk: int = 2048
    aggregate_folds: bool = False
    coarse_gemm: bool = True
    k_partition_gemm: bool = False  # explicit architecture-aligned OE confirmation path
    coarse_vector: bool = True
    coarse_partitions: int = 0
    num_cores: int = 0  # 0 -> hardware profile core count
    trace_enabled: bool = False
    dram3d_tier_scales: tuple[float, ...] | None = None
    # Fine-granularity runs generate O(10^6) tiles/instructions; disabling
    # per-component history (PE phase records, vector issue records,
    # Ramulator completion log) keeps memory bounded on long runs.  Timing
    # and byte accounting are unaffected.
    retain_history: bool = True
    # Cap on in-flight 2048B sub-requests per die.  Ramulator2's FRFCFS
    # scheduler scans its queue every tick, so uncapped streams make C++
    # ticks O(queue depth) and dominate the wall clock.  256 is ~2.5x the
    # latency bandwidth product of the calibrated die (64 channels, ~26 tCK
    # latency, 16 tCK/txn) and leaves saturated-stream timing unchanged.
    dram3d_max_outstanding: int | None = 256
    # Stage P31: merge the PD bundle backend's 128 slice sims into 4
    # per-die 64-channel sims (bit-identical timing, lower wall clock).
    # NOT SUPPORTED under the Step-2 vertical-channel organization
    # (create_bundle_dram3d raises NotImplementedError).
    dram3d_bundle_merged: bool = False
    # Step 2 (G10): vertical-channel shared-interface token buckets.  False
    # makes the limiters transparent (per-die-independent-IO approximation),
    # retained as an A/B sensitivity arm.
    dram3d_interface_aggregation: bool = True
    # Full-traffic placement is opt-in so historical layer-only runs retain
    # their addresses and counters.  ``layer_boundary`` sends embedding,
    # every decoder-layer boundary, final norm, lm_head and logits through
    # DRAM3D; ``fused_decode`` changes only decode activation placement.
    activation_placement: str = "current_dse"


@dataclass(frozen=True)
class LLMDispatchResult:
    """DispatchResult-style record of one layer-scoped event run."""

    workload: str  # "prefill_layer" | "decode_step"
    layer_index: int
    tokens: int
    context: int
    makespan_ps: int
    busy_ps_by_resource: dict[str, int]
    memory_bytes_by_space: dict[str, dict[str, int]]
    dram3d_read_bytes_by_class: dict[str, int]
    dram3d_write_bytes_by_class: dict[str, int]
    gemm_macs: int
    gemm_macs_by_op: dict[str, int]
    vector_elements: int
    executed_gemm_tiles: int
    executed_vector_instructions: int
    # Serving batch size of the IR this run was cut from (1 = pre-batch
    # single-sequence path).
    batch: int = 1
    # PD-separated runs: engine attribution of GEMM MACs ("P"/"D") and the
    # per-op routing decision; empty on homogeneous profiles.
    gemm_macs_by_engine: dict[str, int] = field(default_factory=dict)
    engine_by_op: dict[str, str] = field(default_factory=dict)
    executed_d_engine_tasks: int = 0
    # Additive per-space resource occupancy; summed busy time is not a stall
    # decomposition because memory, compute and NoC may overlap.
    busy_ps_by_memory_space: dict[str, int] = field(default_factory=dict)

    @property
    def dram3d_weight_read_bytes(self) -> int:
        return self.dram3d_read_bytes_by_class.get("weight", 0)

    @property
    def dram3d_kv_read_bytes(self) -> int:
        return self.dram3d_read_bytes_by_class.get("kv", 0)

    @property
    def dram3d_kv_write_bytes(self) -> int:
        return self.dram3d_write_bytes_by_class.get("kv", 0)


class LLMDispatcher:
    """Execute one Qwen3 decoder layer through the event kernel."""

    def __init__(
        self,
        config: Qwen3Config,
        execution: LLMExecutionConfig | None = None,
    ) -> None:
        self.config = config
        self.execution = execution or LLMExecutionConfig()
        hw = load_hardware_config(self.execution.hardware)
        self.hardware = hw
        cycle_ps = int(1e12 / hw.clock_hz)
        num_cores = self.execution.num_cores or hw.cores
        # Array rate model follows the workload GEMM dtype.  ResourceGraph
        # carries the dtype as a body-cycle multiplier: int8/fp8 = 1.0, and
        # bf16/fp16 = 1.0 as well under option B (2026-09-23): the platform
        # array is a native full-rate BF16 array (the LLMCompass fp16
        # caliber), so BF16 sustains 1 MAC/PE/cycle:
        # 262.144 TFLOPS = 32 cores x 64x64 x 1 MAC x 2 ops x 1 GHz, the
        # W16A16 design point frozen in dram3d_stack.json. The earlier
        # composed half-rate BF16 mode (multiplier 2.0, 131.072 TFLOPS) is
        # superseded.
        if config.gemm_dtype in ("bf16", "fp16"):
            array_dtype = "bf16"
        elif config.gemm_dtype in ("fp8", "int8"):
            array_dtype = "int8"
        else:
            raise ValueError(f"unsupported gemm dtype: {config.gemm_dtype}")
        self.resource_graph = ResourceGraph(
            ResourceGraphConfig.from_hardware_config(
                hw, num_cores=num_cores, dtype=array_dtype
            )
            if self.execution.retain_history
            else replace(
                ResourceGraphConfig.from_hardware_config(
                    hw, num_cores=num_cores, dtype=array_dtype
                ),
                retain_event_history=False,
            )
        )
        self.cycle_ps = cycle_ps
        self.num_cores = num_cores
        self.tile_m = self.execution.tile_m or hw.array_rows
        self.tile_n = self.execution.tile_n or hw.array_cols
        self.tile_k = self.execution.tile_k or hw.array_cols
        self.partitions = self.execution.coarse_partitions or num_cores

        # PD-separated organization (design freeze 2026-09-24,
        # process/p16_pd_design_freeze.md): each core carries a MAC-tree
        # D engine next to the systolic P engine; matmuls with
        # M <= m_threshold route to D, larger M to P.  All parameters come
        # from the hardware profile — nothing is hardcoded here.
        self.pd_separated = hw.pd_separated
        self.m_threshold = hw.routing_m_threshold if self.pd_separated else 0
        self.pd_concurrency = hw.pd_concurrency if self.pd_separated else False
        self.activation_placement = self.execution.activation_placement
        if self.activation_placement not in {
            "current_dse", "layer_boundary", "fused_decode"
        }:
            raise ValueError(
                f"unknown activation placement: {self.activation_placement}"
            )
        self._full_traffic = self.activation_placement != "current_dse"
        if self._full_traffic and not self.pd_separated:
            raise NotImplementedError(
                "full layer-boundary traffic currently requires a PD profile"
            )
        # G8: M-block size of the K-partition prefill dataflow (0 = unused,
        # homogeneous profiles never amplify weight reads).
        self.m_blk = 0
        if self.pd_separated:
            if hw.d_engine_mac_lanes_per_core <= 0:
                raise ValueError(
                    "PD profile must set compute.d_engine.mac_lanes_total"
                )
            if not self.pd_concurrency:
                raise ValueError(
                    "PD profile without pd_concurrency is outside the "
                    "frozen design point"
                )

        # Off-chip weight/KV memory follows the hardware profile: the 3D-DRAM
        # stack profile uses the thermally tiered backend; the paired HBM3
        # baseline profile (memory.hbm3 in the JSON) uses 4 native-preset
        # HBM3 stacks behind the same flat address contract, so only the
        # memory system differs between the two runs.  PD-separated profiles
        # (stage P-C) use per-core vertical channels (8 vertical channels of
        # 512 MiB per core, each a 4-die slice sharing one 64 GB/s interface)
        # and a per-core scratchpad staging array — there is NO shared global
        # SRAM on that path.
        if self.pd_separated:
            raw_memory = hw.raw.get("memory", {})
            bundles = raw_memory.get("dram3d", {}).get("vertical_bundles", {})
            hbm3 = raw_memory.get("hbm3", {})
            if hw.vertical_channels_per_core > 0:
                pd_offchip_backend = "dram3d_bundles"
                self.bundle_capacity_bytes = int(
                    bundles.get("capacity_per_core_gb", 0)
                ) * 1024**3
                if self.bundle_capacity_bytes <= 0:
                    raise ValueError("PD profile must set vertical_bundles."
                                     "capacity_per_core_gb")
                bundle_stripe = int(
                    bundles.get("stripe_bytes_per_die_slice", {}).get("value", 0)
                    if isinstance(bundles.get("stripe_bytes_per_die_slice"), dict)
                    else bundles.get("stripe_bytes_per_die_slice", 0)
                )
            elif isinstance(hbm3, dict) and hbm3:
                # G9 paired PD HBM3 arm (gpu_hbm3_baseline_pd.json): the PD
                # per-core address partition rides the flat 4-stack HBM3
                # contract - address core*4GiB + offset lands on stack
                # core//4, so 4 cores share each stack's 819.2 GB/s
                # (204.8 GB/s per core vs the 3D arm's 512 GB/s).
                pd_offchip_backend = "hbm3_tiered"
                layout = hbm3.get("paired_pd_layout", {})
                self.bundle_capacity_bytes = int(
                    layout.get("capacity_per_core_gb", 0)
                ) * 1024**3
                if self.bundle_capacity_bytes <= 0:
                    raise ValueError(
                        "PD HBM3 profile must set memory.hbm3."
                        "paired_pd_layout.capacity_per_core_gb"
                    )
                bundle_stripe = 0
            else:
                raise ValueError(
                    "PD profile must define memory.dram3d.vertical_bundles "
                    "or a memory.hbm3 section with paired_pd_layout"
                )
            # Stage P-F NoC parameters (all from the profile's noc section):
            # mesh aggregate bandwidth + first-order latency =
            # (router + link latency) x average Manhattan hops of the mesh.
            noc = hw.noc if isinstance(hw.noc, dict) else {}
            topo = str(noc.get("topology", "4x8_mesh"))
            try:
                dims = topo.replace("_mesh", "").split("x")
                rows, cols = int(dims[0]), int(dims[1])
            except (ValueError, IndexError):
                rows, cols = 4, 8
            avg_hops = (rows + cols) / 3.0
            noc_latency_ps = int(
                (int(noc.get("router_latency_cycles", 2))
                 + int(noc.get("link_latency_cycles", 1)))
                * avg_hops * cycle_ps
            )
            noc_bw_gbs = float(noc.get("bandwidth_gbs", 0) or 0)
            pd_link_gbs = (
                float(noc.get("pd_link_bytes_per_cycle", 0))
                * hw.clock_hz / 1e9
            )
            backends = create_memory_backends(
                lpddr5_backend="fixed",
                hb_wmem_backend="fixed",
                fixed_latency_ps=0,
                max_outstanding=1,
                dram3d_backend=pd_offchip_backend,
                dram3d_tier_scales=self.execution.dram3d_tier_scales,
                dram3d_retain_history=self.execution.retain_history,
                dram3d_max_outstanding=self.execution.dram3d_max_outstanding,
                pd_data_path=True,
                pd_cores=num_cores,
                pd_scratchpad_capacity_bytes=hw.p_scratchpad_capacity_bytes,
                pd_scratchpad_bandwidth_gbs=hw.p_scratchpad_bandwidth_gbs_per_core,
                pd_scratchpad_latency_ps=hw.p_scratchpad_latency_ps,
                pd_scratchpad_max_outstanding=hw.p_scratchpad_max_outstanding,
                pd_bundle_stripe_bytes=bundle_stripe,
                pd_channels_per_core=hw.vertical_channels_per_core,
                pd_bundle_capacity_bytes=self.bundle_capacity_bytes,
                pd_bundle_merged=self.execution.dram3d_bundle_merged,
                dram3d_interface_aggregation=self.execution.dram3d_interface_aggregation,
                pd_noc_bandwidth_gbs=noc_bw_gbs,
                pd_noc_latency_ps=noc_latency_ps,
                pd_link_bandwidth_gbs=pd_link_gbs,
                pd_link_latency_ps=cycle_ps,
            )
        else:
            offchip_backend = (
                "hbm3_tiered"
                if "hbm3" in hw.raw.get("memory", {})
                else "ramulator_tiered"
            )
            backends = create_memory_backends(
                lpddr5_backend="fixed",
                hb_wmem_backend="fixed",
                fixed_latency_ps=0,
                max_outstanding=1,
                sram_capacity_bytes=hw.global_sram_mb * 1024 * 1024,
                sram_bandwidth_bytes_per_ps=hw.global_sram_bandwidth_bytes_per_ps,
                sram_read_latency_ps=hw.global_sram_read_latency_ps,
                sram_write_latency_ps=hw.global_sram_write_latency_ps,
                sram_max_outstanding=hw.global_sram_max_outstanding,
                dram3d_backend=offchip_backend,
                dram3d_tier_scales=self.execution.dram3d_tier_scales,
                dram3d_retain_history=self.execution.retain_history,
                dram3d_max_outstanding=self.execution.dram3d_max_outstanding,
                dram3d_interface_aggregation=self.execution.dram3d_interface_aggregation,
            )
        self.memory_router = MemoryRouter(backends)
        self._tree_reduce: TreeReduceEngine | None = None
        reduce_raw = hw.noc.get("tree_reduce") if self.pd_separated else None
        if reduce_raw:
            self._tree_reduce = TreeReduceEngine(
                "pd_tree_reduce",
                TreeReduceConfig(
                    cores=num_cores,
                    levels=num_cores.bit_length() - 1,
                    link_bandwidth_gbs=float(hw.noc.get("injection_bandwidth_gbs_per_core", 128)),
                    aggregate_bandwidth_gbs=float(noc_bw_gbs),
                    bisection_bandwidth_gbs=float(hw.noc.get("bisection_bandwidth_gbs", 512)),
                    vector_fp32_per_cycle=int(reduce_raw.get("vector_fp32_per_cycle", 256)),
                    cycle_ps=cycle_ps,
                    fifo_bytes=int(reduce_raw.get("fifo_bytes", 4096)),
                    chunk_bytes=int(reduce_raw.get("chunk_bytes", 4096)),
                    router_latency_ps=noc_latency_ps,
                ),
                queue_depth=2,
            )
        # Activation staging space: per-core scratchpads on the PD path,
        # the shared global SRAM elsewhere.
        self._staging_space = (
            MemorySpace.CORE_SCRATCHPAD if self.pd_separated
            else MemorySpace.GLOBAL_SRAM
        )

        # Vector instruction timings from the hardware profile; IR operation
        # names map onto the profile's named units where one exists.  PD
        # profiles carry the table under p_vector_unit (stage P-C).
        vu = (
            hw.compute.get("p_vector_unit", {})
            if self.pd_separated
            else hw.compute.get("vector_units", {})
        )
        lat = vu.get("instruction_latency_cycles", {})
        ii = vu.get("instruction_initiation_interval", {})
        default = (int(lat.get("default", 3)), int(ii.get("default", 1)))
        self._vector_timings = {
            "softmax": (
                int(lat.get("vsoftmax", default[0])),
                int(ii.get("vsoftmax", default[1])),
            ),
            "silu_mul": (
                int(lat.get("vfpwnl", default[0])),
                int(ii.get("vfpwnl", default[1])),
            ),
        }
        self._vector_default_timing = default

        # Static weight address map.  The historical layer-only layout is
        # unchanged under current_dse.  Full-traffic mode adds norm scales,
        # the untied lm_head and the embedding footprint explicitly.
        gb = DTYPE_BYTES[config.gemm_dtype]
        nb = DTYPE_BYTES[config.norm_dtype]
        d, hq, hkv, i = config.hidden, config.q_dim, config.kv_dim, config.ffn_hidden
        sizes = {
            "q_proj": d * hq,
            "k_proj": d * hkv,
            "v_proj": d * hkv,
            "o_proj": hq * d,
            "ffn_gate": d * i,
            "ffn_up": d * i,
            "ffn_down": i * d,
        }
        self._weight_addresses: dict[str, tuple[int, int]] = {}
        cursor = 0
        for name in _STATIC_GEMM_ORDER:
            size = sizes[name] * gb
            self._weight_addresses[name] = (cursor, size)
            cursor += size
        self._per_layer_weight_names = list(_STATIC_GEMM_ORDER)
        if self._full_traffic:
            norm_sizes = {
                "ln1": d * nb,
                "ln2": d * nb,
                "final_norm": d * nb,
            }
            if config.qk_norm:
                norm_sizes["qk_norm"] = 2 * config.head_dim * nb
            for name in ("ln1", "qk_norm", "ln2"):
                if name not in norm_sizes:
                    continue
                self._weight_addresses[name] = (cursor, norm_sizes[name])
                self._per_layer_weight_names.append(name)
                cursor += norm_sizes[name]
        transaction = 2048
        self._weight_layer_stride = -(-cursor // transaction) * transaction
        if self._full_traffic:
            lm_size = 0 if config.tie_word_embeddings else config.vocab * d * gb
            self._weight_addresses["lm_head"] = (
                config.layers * self._weight_layer_stride, lm_size,
            )
            self._weight_addresses["final_norm"] = (0, d * nb)
        if not self.pd_separated:
            # Flat die-0 weight region guard (homogeneous layout only).  The
            # PD path partitions weights per core over the vertical bundles
            # and checks the per-core bundle capacity below instead.
            if (
                WEIGHT_BASE_DIE * DRAM3D_DIE_CAPACITY_BYTES
                + config.layers * self._weight_layer_stride
                > (WEIGHT_BASE_DIE + 1) * DRAM3D_DIE_CAPACITY_BYTES
            ):
                raise ValueError("model weights exceed the die-0 weight region")

        # KV layout: die 2 upward.  Per layer, one block per sequence; each
        # sequence block is a K region followed by a V region of
        # ``max_context * kv_dim`` bytes (equal-length batch assumption).
        # batch=1 degenerates to the original K-then-V per-layer layout.
        max_context = config.prefill_len + config.decode_len
        self._kv_region_bytes = max_context * hkv * gb
        self._kv_seq_stride = 2 * self._kv_region_bytes
        stride = config.batch * self._kv_seq_stride
        self._kv_layer_stride = -(-stride // transaction) * transaction
        if not self.pd_separated:
            if (
                KV_BASE_DIE * DRAM3D_DIE_CAPACITY_BYTES
                + config.layers * self._kv_layer_stride
                > (KV_BASE_DIE + 2) * DRAM3D_DIE_CAPACITY_BYTES
            ):
                raise ValueError("KV cache exceeds the die-2/3 KV region")

        if self.pd_separated:
            # Per-core bundle layout.  Full mode reserves
            # [layer weights+norms][lm_head][embedding][KV][two activation
            # buffers][logits].  No region overlaps, and the final byte is
            # checked against physical capacity rather than assumed resident.
            share_offsets: dict[str, tuple[int, list[int]]] = {}
            share_cursor = 0
            for name in self._per_layer_weight_names:
                _, size = self._weight_addresses[name]
                base_share, rem = divmod(size, num_cores)
                shares = [base_share] * num_cores
                shares[-1] += rem
                share_offsets[name] = (share_cursor, shares)
                share_cursor += max(shares)
            self._pd_weight_layer_stride = (
                -(-share_cursor // transaction) * transaction
            )
            weight_zone_end = config.layers * self._pd_weight_layer_stride
            if self._full_traffic:
                _, final_size = self._weight_addresses["final_norm"]
                base_share, rem = divmod(final_size, num_cores)
                shares = [base_share] * num_cores
                shares[-1] += rem
                share_offsets["final_norm"] = (weight_zone_end, shares)
                final_end = weight_zone_end + max(shares)
                lm_offset = -(-final_end // transaction) * transaction
                _, lm_size = self._weight_addresses["lm_head"]
                self._weight_addresses["final_norm"] = (weight_zone_end, final_size)
                self._weight_addresses["lm_head"] = (lm_offset, lm_size)
                base_share, rem = divmod(lm_size, num_cores)
                shares = [base_share] * num_cores
                shares[-1] += rem
                share_offsets["lm_head"] = (lm_offset, shares)
                lm_end = lm_offset + max(shares, default=0)
                self._pd_embedding_zone_base = (
                    -(-lm_end // transaction) * transaction
                )
                self._embedding_rows_per_core = -(-config.vocab // num_cores)
                self._embedding_row_bytes = d * nb
                self._pd_kv_zone_base = (
                    self._pd_embedding_zone_base
                    + self._embedding_rows_per_core * self._embedding_row_bytes
                )
            else:
                self._pd_kv_zone_base = weight_zone_end
            self._pd_weight_shares = share_offsets
            per_layer_blocks = -(-config.batch // num_cores)
            self._pd_kv_layer_stride = (
                -(-(per_layer_blocks * self._kv_seq_stride) // transaction)
                * transaction
            )
            kv_end = (
                self._pd_kv_zone_base
                + config.layers * self._pd_kv_layer_stride
            )
            self._layout_end = kv_end
            if self._full_traffic:
                self._activation_rows_per_core = -(
                    -(config.batch * config.prefill_len) // num_cores
                )
                self._activation_row_bytes = d * nb
                self._activation_buffer_stride = (
                    self._activation_rows_per_core * self._activation_row_bytes
                )
                self._pd_activation_zone_base = kv_end
                self._pd_logits_zone_base = kv_end + 2 * self._activation_buffer_stride
                self._logits_rows_per_core = -(-config.batch // num_cores)
                self._logits_row_bytes = config.vocab * nb
                self._layout_end = (
                    self._pd_logits_zone_base
                    + self._logits_rows_per_core * self._logits_row_bytes
                )
            if self._layout_end > self.bundle_capacity_bytes:
                label = "full-model footprint" if self._full_traffic else "weights + KV"
                raise ValueError(
                    f"{label} exceeds the per-core bundle capacity "
                    f"({self._layout_end} > {self.bundle_capacity_bytes})"
                )
            # P-scratchpad residency contract (TASA P-core semantics,
            # stage P-C'): weight/output tile double buffers + one resident
            # x K-slice window must fit the P scratchpad.  The event
            # model treats the scratchpad as a flow; this is the design-level
            # residency budget the flow abstraction stands on.
            budget = hw.sram.get("p_scratchpad", {}).get(
                "residency_budget_kib", {}
            )
            budget_kib = sum(
                int(entry.get("value", 0))
                for key, entry in budget.items()
                if isinstance(entry, dict) and isinstance(entry.get("value"), int)
            )
            sp_kib = hw.p_scratchpad_capacity_bytes // 1024
            # G8 + 2026-10-20 realignment: the budget coefficients are
            # derived, never hardcoded -
            #   W_pp  = A x 2 x array_rows x array_cols x 2 B (per-array ping-pong)
            #   O_pp  = A x 2 x m_blk x array_cols x 4 B (per-array ping-pong)
            #   x_win = m_blk x K-slice x 2 B, worst-case K = ffn_hidden
            #           (down-proj), K-sliced across cores and shared by arrays.
            self.m_blk = hw.routing_m_blk
            if self.m_blk <= 0:
                raise ValueError("PD profile must set compute.routing.m_blk")
            arrays = hw.p_arrays_per_core
            w_pp_kib = (arrays * 2 * hw.array_rows * hw.array_cols * 2) // 1024
            o_pp_kib = (arrays * 2 * self.m_blk * hw.array_cols * 4) // 1024
            # (1) The declared budget must reproduce the declared design
            # point exactly - keeps the JSON ledger honest against m_blk.
            design = budget.get("design_point", {})
            if isinstance(design, dict) and design:
                design_cores = int(design.get("cores_basis", 0)) or hw.cores
                design_kslice = int(design.get("ffn_hidden", 0)) // design_cores
                design_x_kib = (self.m_blk * design_kslice * 2) // 1024
                implied = w_pp_kib + o_pp_kib + design_x_kib
                if budget_kib != implied:
                    raise ValueError(
                        f"residency budget {budget_kib} KiB inconsistent with "
                        f"m_blk={self.m_blk} at the declared design point "
                        f"(implies {implied} KiB: W_pp {w_pp_kib} + O_pp "
                        f"{o_pp_kib} + x_window {design_x_kib})"
                    )
            # (2) The declared budget must fit the physical scratchpad.
            if budget_kib > sp_kib:
                raise ValueError(
                    f"P scratchpad residency budget exceeded: "
                    f"{budget_kib} KiB > {sp_kib} KiB"
                )
            # (3) Model-aware feasibility (2026-10-20): the LOADED model's
            # own requirement at the RUN's core count must fit the capacity,
            # so e.g. Qwen3-14B (2.125 KiB/token) is checked against the
            # same scratchpad as the 8B design point (1.5 KiB/token).
            run_kslice = max(1, self.config.ffn_hidden // self.num_cores)
            run_x_kib = (self.m_blk * run_kslice * 2) // 1024
            required_kib = w_pp_kib + o_pp_kib + run_x_kib
            if required_kib > sp_kib:
                raise ValueError(
                    f"loaded model {self.config.model_name} requires "
                    f"{required_kib} KiB of P scratchpad at m_blk="
                    f"{self.m_blk}, cores={self.num_cores} "
                    f"(> {sp_kib} KiB): W_pp {w_pp_kib} + O_pp {o_pp_kib} "
                    f"+ x_window {run_x_kib}"
                )
        self._prefetched_weights: dict[int, dict[str, list[str]]] = {}

        self._sequence = 0
        self._tile_round_robin = 0
        self._kernel: EventKernel | None = None

    def _acquire_kernel(self) -> EventKernel:
        """Persistent kernel shared by every run of this dispatcher.

        Reused components carry absolute-time state (VectorPipeline's
        per-opcode next-issue time, Ramulator simulation clocks).  Restarting
        kernel time at zero for each run stalls the next run until the
        previous run's final timestamp (observed: decode-after-prefill
        reported 10.39 ms instead of its true 0.32 ms).  A persistent kernel
        keeps the clock monotonic; per-run statistics are interval deltas.
        """
        if self._kernel is None:
            self._kernel = EventKernel(trace_enabled=self.execution.trace_enabled)
            self.memory_router.register_backends(self._kernel)
            self.resource_graph.register(self._kernel)
            if self._tree_reduce is not None:
                self._kernel.register(self._tree_reduce)
        return self._kernel

    # ------------------------------------------------------------------
    # IR extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_layer(
        workload: WorkloadIR, layer_index: int
    ) -> tuple[list[OpIR], dict[str, TensorIR]]:
        """Cut one decoder layer out of a full prefill/decode-step IR.

        The layer's input tensor ``x`` becomes an external input (already
        resident in GLOBAL_SRAM); every op inside a decoder layer depends
        only on intra-layer ops, so the cut is dependency-closed.
        """
        prefix = f"l{layer_index}."
        ops = [op for op in workload.ops if op.op_id.startswith(prefix)]
        if not ops:
            raise ValueError(f"workload has no ops for layer {layer_index}")
        tensors: dict[str, TensorIR] = {}
        for tensor in workload.tensors:
            if not tensor.tensor_id.startswith(prefix):
                continue
            if tensor.tensor_id.endswith(".x"):
                tensor = TensorIR(
                    tensor.tensor_id,
                    tensor.shape,
                    tensor.dtype,
                    producer=None,
                    consumers=tensor.consumers,
                )
            tensors[tensor.tensor_id] = tensor
        return ops, tensors

    @staticmethod
    def _waves(ops: list[OpIR]) -> list[list[OpIR]]:
        pending = {op.op_id: op for op in ops}
        completed: set[str] = set()
        waves: list[list[OpIR]] = []
        while pending:
            ready = [
                op
                for op in ops
                if op.op_id in pending and set(op.data_deps) <= completed
            ]
            if not ready:
                raise RuntimeError(
                    f"decoder-layer dependency deadlock: {sorted(pending)}"
                )
            waves.append(ready)
            for op in ready:
                pending.pop(op.op_id)
                completed.add(op.op_id)
        return waves

    # ------------------------------------------------------------------
    # Address helpers
    # ------------------------------------------------------------------

    def _kv_base(self, layer_index: int, sequence_index: int = 0) -> int:
        if self.pd_separated:
            # Bundle-hosted KV: the sequence block lives entirely in bundle
            # (layer + seq) % cores, after the per-core weight zone.
            host = (layer_index + sequence_index) % self.num_cores
            slot = sequence_index // self.num_cores
            return (
                host * self.bundle_capacity_bytes
                + self._pd_kv_zone_base
                + layer_index * self._pd_kv_layer_stride
                + slot * self._kv_seq_stride
            )
        return (
            KV_BASE_DIE * DRAM3D_DIE_CAPACITY_BYTES
            + layer_index * self._kv_layer_stride
            + sequence_index * self._kv_seq_stride
        )

    def _weight_address(self, op: OpIR, layer_index: int) -> tuple[int, int]:
        short = op.op_id.rsplit(".", 1)[-1]
        try:
            offset, size = self._weight_addresses[short]
        except KeyError as error:
            raise ValueError(f"{op.op_id}: no static weight slot") from error
        base = (
            WEIGHT_BASE_DIE * DRAM3D_DIE_CAPACITY_BYTES
            + layer_index * self._weight_layer_stride
        )
        return base + offset, size

    # ------------------------------------------------------------------
    # Weight prefetch (PD path; stage P-C)
    # ------------------------------------------------------------------

    def _weight_reread_factor(self, engine: str, m_rows: int) -> int:
        """G8: P-routed matmuls re-read each core's weight K-slice
        ceil(M / m_blk) times; decode (M=B<m_blk) and D-routed GEMV are
        1x.  Homogeneous profiles never amplify (m_blk=0)."""
        if self.pd_separated and engine == "P" and self.m_blk > 0:
            return -(-m_rows // self.m_blk)
        return 1

    def _issue_weight_requests(
        self,
        short: str,
        layer_index: int,
        kernel: EventKernel,
        acc: _LayerAccumulator | None,
        engine: str = "P",
        m_rows: int = 1,
    ) -> list[str]:
        """Issue one op's weight DRAM reads; returns completion tokens.

        Accounting (``acc``) happens at the CONSUMING layer: prefetch
        traffic for layer L+1 is issued during layer L but booked to L+1,
        keeping per-layer oracle totals exact.

        TASA-aligned weight paths (stage P-C'): P-routed weights on the PD
        profile stage through the per-core P scratchpad (DRAM read ->
        SP write -> SP read -> compute token); D-routed weights (GEMV,
        TASA E-core analogue) bypass the scratchpad and stream DRAM-direct.
        Homogeneous profiles keep the flat DRAM3D read.

        G8 weight re-read: on the PD path, a P-routed matmul with M rows
        re-reads each core's weight K-slice ceil(M / m_blk) times (the
        resident x window holds only m_blk tokens); decode (M=B<m_blk) and
        all D-routed GEMV stay 1x.  The amplification multiplies BOTH the
        DRAM reads and the SP write/read passes, and is booked to the
        consuming layer like the base traffic.
        """
        tokens: list[str] = []
        if self.pd_separated:
            offset, shares = self._pd_weight_shares[short]
            layer_base = (
                layer_index * self._pd_weight_layer_stride
                if short in self._per_layer_weight_names else 0
            )
            stage = engine == "P"
            reread = self._weight_reread_factor(engine, m_rows)
            sp = (
                self.memory_router.backend_for(MemorySpace.CORE_SCRATCHPAD)
                if stage
                else None
            )
            for rep in range(reread):
                for core, share in enumerate(shares):
                    if share <= 0:
                        continue
                    address = (
                        core * self.bundle_capacity_bytes + layer_base + offset
                    )
                    tag = f"prefetch.{short}" if acc is None else f"l{layer_index}.{short}"
                    token, request = self._memory_request(
                        f"{tag}.r{rep}" if reread > 1 else tag,
                        "weight_read", address, share,
                        is_write=False, space=MemorySpace.DRAM3D,
                    )
                    if stage:
                        # DRAM completion drives the SP write/read chain
                        # event-side; the wave waits on the SP-read token.
                        sp.staged_chain_request(token, core, share)
                        request = replace(
                            request,
                            completion_token=f"{token}.dram",
                            completion_target=sp.name,
                            completion_kind="weight_sp_write",
                            completion_payload=token,
                            produce_completion_token=False,
                        )
                    self._accept_with_retry(self.memory_router, request, kernel)
                    tokens.append(token)
        else:
            reread = 1
            offset, size = self._weight_addresses[short]
            address = (
                WEIGHT_BASE_DIE * DRAM3D_DIE_CAPACITY_BYTES
                + layer_index * self._weight_layer_stride
                + offset
            )
            token, request = self._memory_request(
                f"l{layer_index}.{short}", "weight_read", address, size,
                is_write=False, space=MemorySpace.DRAM3D,
            )
            self._accept_with_retry(self.memory_router, request, kernel)
            tokens.append(token)
        if acc is not None:
            size = self._weight_addresses[short][1]
            acc.add_dram3d("weight", size * reread, False)
        return tokens

    def _maybe_prefetch_next_weights(
        self, layer_index: int, kernel: EventKernel, workload_name: str
    ) -> None:
        """PD weight prefetch: issue the next layer's weight reads so they
        overlap the current layer's compute (removes the wave-serialized
        DRAM weight-inbound segment found at stage P-B).

        The staging mode follows the CONSUMING layer's route: mid-loop the
        next layer runs the same phase; at the last prefill layer the
        prefetched layer-0 weights are consumed by decode (M = batch), so
        the boundary layer's prefetch uses the decode route.
        """
        target = (layer_index + 1) % self.config.layers
        if target in self._prefetched_weights:
            return
        same_phase = workload_name == "prefill_layer" and target > layer_index
        m_next = (
            self.config.prefill_len * self.config.batch
            if same_phase
            else self.config.batch
        )
        engine = "D" if m_next <= self.m_threshold else "P"
        table: dict[str, list[str]] = {}
        for short in _STATIC_GEMM_ORDER:
            table[short] = self._issue_weight_requests(
                short, target, kernel, None, engine, m_next
            )
        self._prefetched_weights[target] = table

    # ------------------------------------------------------------------
    # Request issue
    # ------------------------------------------------------------------

    def _accept_with_retry(self, resource: Any, request: Any, kernel: EventKernel) -> Accepted:
        result = resource.try_accept(request, kernel.now_ps, kernel)
        attempts = 0
        while not isinstance(result, Accepted):
            if not isinstance(result, Retry):
                raise RuntimeError(f"unexpected non-Accepted result: {result}")
            kernel.run(require_tokens=(result.wakeup_token,))
            result = resource.try_accept(request, kernel.now_ps, kernel)
            attempts += 1
            if attempts > 10000:
                raise RuntimeError("excessive retry attempts in LLMDispatcher")
        return result

    def _memory_request(
        self,
        op_id: str,
        stage: str,
        address: int,
        size_bytes: int,
        *,
        is_write: bool,
        space: MemorySpace,
    ) -> tuple[str, MemoryRequest]:
        self._sequence += 1
        token = f"{op_id}.{stage}.{self._sequence}.done"
        request = MemoryRequest(
            request_id=f"{op_id}.{stage}.{self._sequence}",
            address=address,
            size_bytes=size_bytes,
            is_write=is_write,
            completion_token=token,
            memory_space=space,
        )
        return token, request

    @staticmethod
    def _tensor_bytes(tensors: dict[str, TensorIR], tensor_id: str) -> int:
        tensor = tensors[tensor_id]
        elements = 1
        for dim in tensor.shape:
            elements *= dim
        return elements * DTYPE_BYTES[tensor.dtype]

    def _activation_in_dram(self, workload_name: str) -> bool:
        return self._full_traffic and (
            self.activation_placement == "layer_boundary"
            or workload_name.startswith("prefill")
        )

    def _dram_request(
        self,
        op_id: str,
        stage: str,
        address: int,
        size_bytes: int,
        traffic_class: str,
        is_write: bool,
        acc: _LayerAccumulator,
        kernel: EventKernel,
    ) -> str:
        token, request = self._memory_request(
            op_id, stage, address, size_bytes,
            is_write=is_write, space=MemorySpace.DRAM3D,
        )
        self._accept_with_retry(self.memory_router, request, kernel)
        acc.add_dram3d(traffic_class, size_bytes, is_write)
        return token

    def _issue_embedding_reads(
        self,
        op: OpIR,
        tensors: dict[str, TensorIR],
        acc: _LayerAccumulator,
        kernel: EventKernel,
    ) -> list[str]:
        """Gather one BF16 row per token; never stream the full table."""
        rows = self._tensor_bytes(tensors, op.outputs[0]) // self._embedding_row_bytes
        tokens = []
        for row in range(rows):
            # The IR carries token counts, not token ids.  Deterministic row
            # ids exercise real gather addresses without inventing accuracy
            # or content-dependent timing claims.
            embedding_row = row % self.config.vocab
            core, local_row = divmod(embedding_row, self._embedding_rows_per_core)
            address = (
                core * self.bundle_capacity_bytes
                + self._pd_embedding_zone_base
                + local_row * self._embedding_row_bytes
            )
            tokens.append(self._dram_request(
                op.op_id, f"embedding_row.{row}", address,
                self._embedding_row_bytes, "embedding", False, acc, kernel,
            ))
        return tokens

    def _issue_activation_rows(
        self,
        op_id: str,
        buffer_index: int,
        start_row: int,
        row_count: int,
        total_rows: int,
        is_write: bool,
        acc: _LayerAccumulator,
        kernel: EventKernel,
    ) -> list[str]:
        """Transfer hidden rows through the two reusable DRAM buffers."""
        rows_per_core = -(-total_rows // self.num_cores)
        tokens = []
        row = start_row
        end_row = start_row + row_count
        while row < end_row:
            core, local_row = divmod(row, rows_per_core)
            count = min(end_row - row, rows_per_core - local_row)
            address = (
                core * self.bundle_capacity_bytes
                + self._pd_activation_zone_base
                + buffer_index * self._activation_buffer_stride
                + local_row * self._activation_row_bytes
            )
            tokens.append(self._dram_request(
                op_id, f"activation.{row}", address,
                count * self._activation_row_bytes,
                "activation", is_write, acc, kernel,
            ))
            row += count
        return tokens

    def _issue_logits_writes(
        self,
        op: OpIR,
        acc: _LayerAccumulator,
        kernel: EventKernel,
    ) -> list[str]:
        tokens = []
        for sequence in range(self.config.batch):
            core, local_row = divmod(sequence, self._logits_rows_per_core)
            address = (
                core * self.bundle_capacity_bytes
                + self._pd_logits_zone_base
                + local_row * self._logits_row_bytes
            )
            tokens.append(self._dram_request(
                op.op_id, f"logits.{sequence}", address,
                self._logits_row_bytes, "logits", True, acc, kernel,
            ))
        return tokens

    # ------------------------------------------------------------------
    # NoC / PD-link transfers (PD path, stage P-F)
    # ------------------------------------------------------------------
    #
    # Traffic formulas (K-partition dataflow, design freeze 2026-09-24):
    # - x distribution into every GEMM: A-operand bytes = batch x m x k x gb
    #   cross the mesh ONCE (K-sliced to the 32 cores for P-routed ops;
    #   multicast for D-routed GEMV, also counted once);
    # - K-partition partial-sum reduction out of every P-routed GEMM:
    #   all-to-one collect of FP32 partials (m x n x 4 B x (cores-1)/cores)
    #   + one multicast return of the narrowed BF16 output (m x n x 2 B);
    # - P<->D dedicated-link crossings: a tensor crosses when its producer
    #   and consumer ops execute on different engines (engine sides are
    #   resolved per layer in _op_sides; vector ops follow their producer
    #   GEMM's side by data locality);
    # - kv_append: K/V bytes cross the mesh once to the hosting bundle.
    #
    # Attention qk/pv are per-(sequence, head) core-local: no distribution,
    # no reduction.

    def _op_sides(
        self,
        ops: list[OpIR],
        tensors: dict[str, TensorIR],
        default_side: str,
    ) -> dict[str, str]:
        """Engine side per op for PD-link crossing detection."""
        producer_of = {
            t.tensor_id: t.producer for t in tensors.values() if t.producer
        }
        sides: dict[str, str] = {}
        for op in ops:
            if op.kind == "gemm":
                sides[op.op_id] = self._route_engine(op)
        for op in ops:
            if op.kind == "gemm":
                continue
            side = default_side
            for tensor_id in op.inputs:
                producer = producer_of.get(tensor_id)
                if producer in sides:
                    side = sides[producer]
                    break
            sides[op.op_id] = side
        return sides

    def _link_transfer(
        self,
        op_id: str,
        stage: str,
        size_bytes: int,
        space: MemorySpace,
        acc: _LayerAccumulator,
        kernel: EventKernel,
    ) -> str:
        token, request = self._memory_request(
            op_id, stage, 0, size_bytes,
            is_write=False, space=space,
        )
        self._accept_with_retry(
            self.memory_router.backend_for(space), request, kernel
        )
        acc.add_space(space, size_bytes, False)
        return token

    # ------------------------------------------------------------------
    # Per-op phases
    # ------------------------------------------------------------------

    def _issue_inbound(
        self,
        op: OpIR,
        tensors: dict[str, TensorIR],
        layer_index: int,
        acc: _LayerAccumulator,
        kernel: EventKernel,
    ) -> list[str]:
        tokens: list[str] = []
        short = op.op_id.rsplit(".", 1)[-1]
        if self._full_traffic and op.kind == "embed":
            tokens.extend(self._issue_embedding_reads(op, tensors, acc, kernel))
        if (
            self._full_traffic and op.kind == "vector"
            and short in self._weight_addresses
        ):
            tokens.extend(self._issue_weight_requests(
                short, max(layer_index, 0), kernel, acc, "D", 1,
            ))
        if (
            op.op_id == "final_norm"
            and self._activation_in_dram(self._current_workload_name)
        ):
            total_rows = int(tensors[op.inputs[0]].shape[0])
            tokens.extend(self._issue_activation_rows(
                op.op_id, self.config.layers % 2, 0, total_rows, total_rows,
                False, acc, kernel,
            ))
        if (
            op.op_id == "lm_head"
            and self._activation_in_dram(self._current_workload_name)
        ):
            total_rows = int(tensors[op.inputs[0]].shape[0])
            tokens_per_sequence = total_rows // self.config.batch
            for sequence in range(self.config.batch):
                row = sequence * tokens_per_sequence + tokens_per_sequence - 1
                tokens.extend(self._issue_activation_rows(
                    op.op_id, (self.config.layers + 1) % 2,
                    row, 1, total_rows, False, acc, kernel,
                ))
        if op.kind == "memory":
            # kv_append sources K/V from on-chip staging.
            size = int(op.attrs["bytes"])
            token, request = self._memory_request(
                op.op_id, "gsram_read", 0, size,
                is_write=False, space=self._staging_space,
            )
            self._accept_with_retry(
                self.memory_router.backend_for(self._staging_space), request, kernel
            )
            acc.add_space(self._staging_space, size, False)
            tokens.append(token)
            return tokens

        for tensor_id in op.inputs:
            size = self._tensor_bytes(tensors, tensor_id)
            if op.attrs.get("last_token_only"):
                size = (
                    self.config.batch * self.config.hidden
                    * DTYPE_BYTES[tensors[tensor_id].dtype]
                )
            if size == 0:
                continue
            token, request = self._memory_request(
                op.op_id, f"gsram_read.{tensor_id}", 0, size,
                is_write=False, space=self._staging_space,
            )
            self._accept_with_retry(
                self.memory_router.backend_for(self._staging_space), request, kernel
            )
            acc.add_space(self._staging_space, size, False)
            tokens.append(token)

        if op.kind == "gemm" and self.pd_separated:
            # Stage P-F NoC flows: x distribution into the GEMM (K-sliced
            # for P, multicast for D — both counted once) and P<->D link
            # crossings of input tensors whose producer lives on the other
            # engine.  Attention (qk/pv) is per-(seq, head) core-local and
            # carries no distribution traffic.
            gb = DTYPE_BYTES[self.config.gemm_dtype]
            if op.attrs.get("static_weight"):
                a_bytes = (
                    int(op.attrs.get("batch", 1))
                    * int(op.attrs["m"]) * int(op.attrs["k"]) * gb
                )
                tokens.append(
                    self._link_transfer(op.op_id, "noc_x_dist", a_bytes,
                                        MemorySpace.NOC, acc, kernel)
                )
            my_side = self._layer_sides.get(op.op_id, "P")
            for tensor_id in op.inputs:
                producer = self._layer_producers.get(tensor_id)
                if (
                    producer is not None
                    and self._layer_sides.get(producer, my_side) != my_side
                ):
                    size = self._tensor_bytes(tensors, tensor_id)
                    if op.attrs.get("last_token_only"):
                        size = (
                            self.config.batch * self.config.hidden
                            * DTYPE_BYTES[tensors[tensor_id].dtype]
                        )
                    tokens.append(
                        self._link_transfer(
                            op.op_id, f"pd_link.{tensor_id}", size,
                            MemorySpace.PD_LINK, acc, kernel,
                        )
                    )

        if op.kind == "gemm" and op.attrs.get("static_weight"):
            short = op.op_id.rsplit(".", 1)[-1]
            size = self._weight_addresses[short][1]
            engine = self._route_engine(op)
            m_rows = int(op.attrs["m"])
            # G8: weight re-read amplification for P-routed PD matmuls.
            reread = self._weight_reread_factor(engine, m_rows)
            prefetched = self._prefetched_weights.get(layer_index, {}).pop(
                short, None
            )
            if prefetched is not None:
                # Weight reads were issued during the previous layer's
                # compute (PD prefetch); only the completion wait remains.
                # Bytes are booked to THIS (consuming) layer.
                tokens.extend(prefetched)
                acc.add_dram3d("weight", size * reread, False)
            else:
                tokens.extend(
                    self._issue_weight_requests(
                        short, layer_index, kernel, acc, engine, m_rows,
                    )
                )
            if self.pd_separated and engine == "P":
                # TASA P-core staging (stage P-C'): the weight share passes
                # the P scratchpad twice (write + read) per re-read pass
                # (G8); booked to the consuming layer, consistent with the
                # prefetch rule.
                acc.add_space(MemorySpace.CORE_SCRATCHPAD, size * reread, True)
                acc.add_space(MemorySpace.CORE_SCRATCHPAD, size * reread, False)

        if op.kind == "gemm" and int(op.attrs.get("kv_physical_read_bytes", 0)):
            # Decode attention: physical n_kv-head KV footprint from die 2.
            # qk reads the K region, pv the V region of its sequence block.
            per_op = int(op.attrs["kv_physical_read_bytes"])
            role = op.attrs.get("attention_role")
            seq = int(op.attrs.get("sequence_index", 0))
            region_offset = self._kv_region_bytes if role == "pv" else 0
            address = self._kv_base(layer_index, seq) + region_offset
            token, request = self._memory_request(
                op.op_id, "kv_read", address, per_op,
                is_write=False, space=MemorySpace.DRAM3D,
            )
            self._accept_with_retry(self.memory_router, request, kernel)
            acc.add_dram3d("kv", per_op, False)
            tokens.append(token)
        return tokens

    def _issue_interleaved(
        self,
        core_groups: list[tuple[Any, list[Any]]],
        tokens: list[str],
        acc: _LayerAccumulator,
        kernel: EventKernel,
        *,
        gemm: bool,
    ) -> None:
        """Issue (core, task-chain) groups fold-interleaved across cores.

        Within a group, tasks are token/hazard dependent and must stay in
        order on one core.  Issuing one whole chain before the next group
        blocks on that core's finite queue while all other cores idle
        (measured: 30x makespan inflation on fine-granularity decode GEMVs).
        Sweeping fold-by-fold keeps every core's queue fed; the PE/vector
        scoreboards still enforce the intra-chain dependencies.
        """
        max_len = max((len(group) for _, group in core_groups), default=0)
        for fold in range(max_len):
            for core, group in core_groups:
                if fold >= len(group):
                    continue
                task = group[fold]
                if gemm:
                    accepted = self._accept_with_retry(core.pe, task, kernel)
                    acc.executed_gemm_tiles += 1
                else:
                    accepted = self._accept_with_retry(core.vector, task, kernel)
                    acc.executed_vector_instructions += 1
                tokens.append(accepted.completion_token)

    def _route_engine(self, op: OpIR) -> str:
        """M_t routing (design freeze): M <= m_threshold -> D, else P.

        Decode weight GEMMs have M = batch and decode attention is
        per-sequence M=1, so decode lands on D whenever B <= m_threshold;
        prefill (M = tokens x B) always lands on P.  Homogeneous profiles
        (no D engine) always route to P.
        """
        if not self.pd_separated:
            return "P"
        return "D" if int(op.attrs["m"]) <= self.m_threshold else "P"

    def _issue_d_engine(
        self,
        op: OpIR,
        batch: int,
        acc: "_LayerAccumulator",
        kernel: EventKernel,
    ) -> list[str]:
        """Issue one D-routed GEMM as MAC-tree tasks spread over the cores.

        Work splits evenly across ``self.partitions`` D engines (round-robin
        over cores); tasks carry dense per-sub-GEMM MACs (D-routed ops are
        never causal — causal attention is prefill-only and stays on P).
        The MAC tree has no fill/drain and no fold-chain dependencies, so
        tasks are independent and simply all issued.
        """
        tokens: list[str] = []
        m, n, k = (int(op.attrs["m"]), int(op.attrs["n"]), int(op.attrs["k"]))
        for batch_index in range(batch):
            op_id = f"{op.op_id}.h{batch_index}" if batch > 1 else op.op_id
            sub_macs = m * n * k
            base, rem = divmod(sub_macs, self.partitions)
            for part in range(self.partitions):
                chunk = base + (1 if part < rem else 0)
                if chunk <= 0:
                    continue
                core = self.resource_graph.cores[
                    self._tile_round_robin % self.num_cores
                ]
                self._tile_round_robin += 1
                if core.d is None:
                    raise RuntimeError("D routing without a D engine resource")
                task = DEngineTask(
                    request_id=f"{op_id}.d{part}",
                    macs=chunk,
                    completion_token=f"{op_id}.d{part}.done",
                )
                accepted = self._accept_with_retry(core.d, task, kernel)
                acc.executed_d_engine_tasks += 1
                tokens.append(accepted.completion_token)
        return tokens

    def _issue_compute(
        self,
        op: OpIR,
        acc: _LayerAccumulator,
        kernel: EventKernel,
    ) -> list[str]:
        tokens: list[str] = []
        if op.kind == "gemm":
            batch = int(op.attrs.get("batch", 1))
            causal = bool(op.attrs.get("causal", False))
            role = op.attrs.get("attention_role")
            engine = self._route_engine(op)
            if self.pd_separated:
                acc.engine_by_op[op.op_id] = engine
            if engine == "D":
                tokens.extend(self._issue_d_engine(op, batch, acc, kernel))
            else:
                core_groups: list[tuple[Any, list[Any]]] = []
                for batch_index in range(batch):
                    op_id = (
                        f"{op.op_id}.h{batch_index}" if batch > 1 else op.op_id
                    )
                    gemm = GemmOp(
                        op_id,
                        int(op.attrs["m"]),
                        int(op.attrs["n"]),
                        int(op.attrs["k"]),
                        self.tile_m,
                        self.tile_n,
                        self.tile_k,
                    )
                    if self.execution.k_partition_gemm:
                        tiles = lower_gemm_k_partition(gemm, self.partitions)
                    else:
                        tiles = lower_gemm(
                            gemm,
                            aggregate_folds=self.execution.aggregate_folds,
                            coarse=self.execution.coarse_gemm,
                            coarse_partitions=self.partitions,
                        )
                    # Fold chains of one output rectangle are token-dependent and
                    # PEArray re-dispatches only on its own completions, so a chain
                    # must stay on one core.  Round-robin over output rectangles.
                    tile_groups: dict[tuple[int, int], list[GemmTile]] = {}
                    for tile in tiles:
                        if causal and not self._tile_touches_causal(tile, role):
                            continue
                        tile_groups.setdefault((tile.m_start, tile.n_start), []).append(tile)
                    for group in tile_groups.values():
                        if self.execution.k_partition_gemm:
                            for tile in group:
                                core = self.resource_graph.cores[tile.fold_index % self.num_cores]
                                core_groups.append((core, [tile]))
                        else:
                            core = self.resource_graph.cores[
                                self._tile_round_robin % self.num_cores
                            ]
                            self._tile_round_robin += 1
                            core_groups.append((core, group))
                self._issue_interleaved(core_groups, tokens, acc, kernel, gemm=True)
            # MAC accounting follows the per-op IR contract, identical to
            # calculate_ir_stats; tiles/tasks are a timing model only.
            macs = int(
                op.attrs.get(
                    "macs",
                    batch
                    * int(op.attrs["m"])
                    * int(op.attrs["n"])
                    * int(op.attrs["k"]),
                )
            )
            acc.gemm_macs += macs
            acc.gemm_macs_by_op[op.op_id] = macs
            if self.pd_separated:
                acc.gemm_macs_by_engine[engine] = (
                    acc.gemm_macs_by_engine.get(engine, 0) + macs
                )
        elif op.kind in {"vector", "softmax"}:
            elements = int(op.attrs.get("elements", 0))
            if op.kind == "softmax":
                rows = int(op.attrs["rows"])
                columns = int(op.attrs["columns"])
                if self.execution.coarse_vector:
                    instructions = lower_softmax_coarse(
                        op.op_id,
                        rows,
                        columns,
                        self.execution.vector_chunk,
                        self._vector_timings,
                        partitions=self.partitions,
                    )
                else:
                    instructions = lower_softmax(
                        op.op_id, rows, columns, self.execution.vector_chunk,
                        self._vector_timings,
                    )
                elements = rows * columns
            else:
                operation = str(op.attrs["operation"])
                if self.execution.coarse_vector:
                    instructions = lower_vector_coarse(
                        VectorOp(op.op_id, elements, self.execution.vector_chunk,
                                 (operation,)),
                        self._vector_timings,
                        partitions=self.partitions,
                    )
                else:
                    instructions = lower_vector_chain(
                        op.op_id, elements, self.execution.vector_chunk,
                        (operation,), self._vector_timings,
                    )
            # Keep each dependency/hazard group on one core: VectorPipeline
            # resolves register hazards and blocked entries only against its
            # own completions.  Softmax groups by row, element-wise chains by
            # chunk.
            group_keys: list[Any]
            if op.kind == "softmax":
                columns = int(op.attrs["columns"])
                group_keys = [ins.element_offset // columns for ins in instructions]
            else:
                group_keys = [ins.chunk_index for ins in instructions]
            instruction_groups: dict[Any, list[Any]] = {}
            for key, instruction in zip(group_keys, instructions):
                instruction_groups.setdefault(key, []).append(instruction)
            core_groups = [
                (self.resource_graph.cores[group_index % self.num_cores], group)
                for group_index, group in enumerate(instruction_groups.values())
            ]
            self._issue_interleaved(core_groups, tokens, acc, kernel, gemm=False)
            acc.vector_elements += elements
        return tokens

    @staticmethod
    def _tile_touches_causal(tile: GemmTile, role: Any) -> bool:
        """Block-causal filter: drop tiles fully above the diagonal.

        qk tiles span (m=query rows) x (n=key columns); pv tiles span
        (m=query rows) with the contraction over k=key positions.  Coarse
        tiles keep the full K dimension, so the filter binds only where the
        lowering exposes the key axis.
        """
        if role == "qk":
            return tile.n_start <= tile.m_start + tile.m_size - 1
        if role == "pv":
            return tile.k_start <= tile.m_start + tile.m_size - 1
        return True

    def _issue_outbound(
        self,
        op: OpIR,
        tensors: dict[str, TensorIR],
        layer_index: int,
        tokens_count: int,
        context: int,
        acc: _LayerAccumulator,
        kernel: EventKernel,
    ) -> list[str]:
        tokens: list[str] = []
        if (
            op.kind == "embed"
            and self._activation_in_dram(self._current_workload_name)
        ):
            total_rows = int(tensors[op.outputs[0]].shape[0])
            tokens.extend(self._issue_activation_rows(
                op.op_id, 0, 0, total_rows, total_rows,
                True, acc, kernel,
            ))
        if (
            op.op_id == "final_norm"
            and self._activation_in_dram(self._current_workload_name)
        ):
            total_rows = int(tensors[op.outputs[0]].shape[0])
            tokens.extend(self._issue_activation_rows(
                op.op_id, (self.config.layers + 1) % 2,
                0, total_rows, total_rows, True, acc, kernel,
            ))
        if self._full_traffic and op.op_id == "lm_head":
            tokens.extend(self._issue_logits_writes(op, acc, kernel))
        if op.kind == "memory" and op.attrs.get("operation") == "kv_append":
            gb = DTYPE_BYTES[self.config.gemm_dtype]
            t = tokens_count
            per_part = t * self.config.kv_dim * gb
            if 2 * per_part != int(op.attrs["bytes"]):
                raise RuntimeError(f"{op.op_id}: kv_append byte contract mismatch")
            seq = int(op.attrs.get("sequence_index", 0))
            # Token slots already in the cache: context - t.
            token_base = context - t
            for part, region_offset in (("k", 0), ("v", self._kv_region_bytes)):
                address = (
                    self._kv_base(layer_index, seq)
                    + region_offset
                    + token_base * self.config.kv_dim * gb
                )
                token, request = self._memory_request(
                    op.op_id, f"kv_append.{part}", address, per_part,
                    is_write=True, space=MemorySpace.DRAM3D,
                )
                self._accept_with_retry(self.memory_router, request, kernel)
                acc.add_dram3d("kv", per_part, True)
                tokens.append(token)
            if self.pd_separated:
                # K/V cross the mesh once to the hosting bundle (stage P-F).
                tokens.append(
                    self._link_transfer(op.op_id, "noc_kv_append",
                                        2 * per_part, MemorySpace.NOC,
                                        acc, kernel)
                )
            return tokens

        if (
            self.pd_separated
            and op.kind == "gemm"
            and op.attrs.get("static_weight")
            and self._route_engine(op) == "P"
        ):
            b = int(op.attrs.get("batch", 1))
            m, n = int(op.attrs["m"]), int(op.attrs["n"])
            if self._tree_reduce is not None:
                partial_bytes = b * m * n * 4
                task = TreeReduceTask(
                    request_id=f"{op.op_id}.tree_reduce",
                    partial_bytes=partial_bytes,
                    output_elements=b * m * n,
                    output_bytes=b * m * n * 2,
                    completion_token=f"{op.op_id}.tree_reduce.done",
                )
                accepted = self._accept_with_retry(
                    self._tree_reduce, task, kernel
                )
                tokens.append(accepted.completion_token)
                acc.add_space(
                    MemorySpace.NOC,
                    partial_bytes * (self.num_cores - 1) + task.output_bytes,
                    False,
                )
            else:
                # Legacy terminal-port approximation: per-core-average collect
                # share plus one narrowed BF16 return.  Retained for the old
                # profile only; it is not the full-collective byte total.
                red_bytes = (
                    int(b * m * n * 4 * (self.num_cores - 1) / self.num_cores)
                    + b * m * n * 2
                )
                tokens.append(
                    self._link_transfer(op.op_id, "noc_reduce", red_bytes,
                                        MemorySpace.NOC, acc, kernel)
                )

        for tensor_id in op.outputs:
            size = self._tensor_bytes(tensors, tensor_id)
            if size == 0:
                continue
            token, request = self._memory_request(
                op.op_id, f"gsram_write.{tensor_id}", 0, size,
                is_write=True, space=self._staging_space,
            )
            self._accept_with_retry(
                self.memory_router.backend_for(self._staging_space), request, kernel
            )
            acc.add_space(self._staging_space, size, True)
            tokens.append(token)
        return tokens

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def _run_layer(
        self,
        workload: WorkloadIR,
        layer_index: int,
        workload_name: str,
        prefetch_next: bool = False,
        op_id: str | None = None,
    ) -> LLMDispatchResult:
        if layer_index >= 0:
            ops, tensors = self._extract_layer(workload, layer_index)
        else:
            if op_id is None:
                raise ValueError("non-layer execution requires op_id")
            source = next(op for op in workload.ops if op.op_id == op_id)
            # The dependency is satisfied by the preceding scope in a full
            # phase run; the isolated scope itself is dependency-closed.
            ops = [OpIR(
                source.op_id, source.kind, source.inputs, source.outputs,
                data_deps=(), attrs=source.attrs,
            )]
            tensor_ids = set(source.inputs) | set(source.outputs)
            tensors = {
                tensor.tensor_id: tensor for tensor in workload.tensors
                if tensor.tensor_id in tensor_ids
            }
        context = int(workload.metadata["context"])
        tokens_count = int(workload.metadata["tokens"])
        self._current_workload_name = workload_name

        # Stage P-F: per-layer engine-side map for PD-link crossings.
        # Vector/softmax ops follow their producer GEMM's side (data
        # locality); the default covers decode layers whose weight GEMMs
        # are D-routed (B <= m_threshold) — the whole pipeline is D-side.
        if self.pd_separated:
            default_side = (
                "D"
                if workload_name == "decode_step"
                and self.config.batch <= self.m_threshold
                else "P"
            )
            self._layer_sides = self._op_sides(ops, tensors, default_side)
            self._layer_producers = {
                t.tensor_id: t.producer for t in tensors.values() if t.producer
            }
        else:
            self._layer_sides = {}
            self._layer_producers = {}

        kernel = self._acquire_kernel()
        run_start_ps = kernel.now_ps

        # PD weight prefetch: issue the next layer's weight reads up front so
        # they overlap this layer's compute.  Only loop drivers
        # (prefetch_next=True) enable this; single-shot runs keep clean
        # per-layer accounting (no unconsumed prefetch traffic).
        if self.pd_separated and prefetch_next and layer_index >= 0:
            self._maybe_prefetch_next_weights(layer_index, kernel, workload_name)

        pe_busy_before = [core.pe.busy_ps for core in self.resource_graph.cores]
        vector_busy_before = [
            core.vector.busy_ps for core in self.resource_graph.cores
        ]
        d_busy_before = [
            core.d.busy_ps if core.d is not None else 0
            for core in self.resource_graph.cores
        ]
        tree_busy_before = self._tree_reduce.busy_ps if self._tree_reduce else 0
        memory_busy_before = self.memory_router.busy_ps
        memory_space_busy_before = {
            space: backend.busy_ps
            for space, backend in self.memory_router.backends.items()
        }

        acc = _LayerAccumulator()
        if layer_index >= 0 and self._activation_in_dram(workload_name):
            total_rows = self.config.batch * tokens_count
            boundary_tokens = self._issue_activation_rows(
                f"l{layer_index}.input", layer_index % 2,
                0, total_rows, total_rows, False, acc, kernel,
            )
            kernel.run(require_tokens=tuple(boundary_tokens))
            for token in boundary_tokens:
                kernel.retire_token(token)
        for wave in self._waves(ops):
            phase_tokens: list[str] = []
            for op in wave:
                phase_tokens.extend(
                    self._issue_inbound(op, tensors, layer_index, acc, kernel)
                )
            if phase_tokens:
                kernel.run(require_tokens=tuple(phase_tokens))
                for token in phase_tokens:
                    kernel.retire_token(token)

            phase_tokens = []
            for op in wave:
                phase_tokens.extend(self._issue_compute(op, acc, kernel))
            if phase_tokens:
                kernel.run(require_tokens=tuple(phase_tokens))
                for token in phase_tokens:
                    kernel.retire_token(token)

            phase_tokens = []
            for op in wave:
                phase_tokens.extend(
                    self._issue_outbound(
                        op, tensors, layer_index, tokens_count, context, acc, kernel
                    )
                )
            if phase_tokens:
                kernel.run(require_tokens=tuple(phase_tokens))
                for token in phase_tokens:
                    kernel.retire_token(token)

        if layer_index >= 0 and self._activation_in_dram(workload_name):
            total_rows = self.config.batch * tokens_count
            boundary_tokens = self._issue_activation_rows(
                f"l{layer_index}.output", (layer_index + 1) % 2,
                0, total_rows, total_rows, True, acc, kernel,
            )
            kernel.run(require_tokens=tuple(boundary_tokens))
            for token in boundary_tokens:
                kernel.retire_token(token)

        busy_ps_by_resource = {
            "pe_array": sum(
                core.pe.busy_ps - before
                for core, before in zip(self.resource_graph.cores, pe_busy_before)
            ),
            "vector_pipeline": sum(
                core.vector.busy_ps - before
                for core, before in zip(self.resource_graph.cores, vector_busy_before)
            ),
            "memory": self.memory_router.busy_ps - memory_busy_before,
        }
        if self.pd_separated:
            busy_ps_by_resource["d_engine"] = sum(
                (core.d.busy_ps if core.d is not None else 0) - before
                for core, before in zip(self.resource_graph.cores, d_busy_before)
            )
        if self._tree_reduce is not None:
            busy_ps_by_resource["tree_reduce"] = (
                self._tree_reduce.busy_ps - tree_busy_before
            )
        return LLMDispatchResult(
            workload=workload_name,
            layer_index=layer_index,
            tokens=tokens_count,
            context=context,
            makespan_ps=kernel.now_ps - run_start_ps,
            busy_ps_by_resource=busy_ps_by_resource,
            memory_bytes_by_space={
                space: dict(sorted(sides.items()))
                for space, sides in sorted(acc.memory_bytes_by_space.items())
            },
            dram3d_read_bytes_by_class=dict(sorted(acc.dram3d_read.items())),
            dram3d_write_bytes_by_class=dict(sorted(acc.dram3d_write.items())),
            gemm_macs=acc.gemm_macs,
            gemm_macs_by_op=dict(sorted(acc.gemm_macs_by_op.items())),
            vector_elements=acc.vector_elements,
            executed_gemm_tiles=acc.executed_gemm_tiles,
            executed_vector_instructions=acc.executed_vector_instructions,
            batch=int(workload.metadata.get("batch", 1)),
            gemm_macs_by_engine=dict(sorted(acc.gemm_macs_by_engine.items())),
            engine_by_op=dict(sorted(acc.engine_by_op.items())),
            executed_d_engine_tasks=acc.executed_d_engine_tasks,
        )

    @staticmethod
    def _combine_phase_results(
        results: list[LLMDispatchResult], workload_name: str
    ) -> LLMDispatchResult:
        first = results[0]
        busy: dict[str, int] = {}
        memory: dict[str, dict[str, int]] = {}
        reads: dict[str, int] = {}
        writes: dict[str, int] = {}
        macs_by_op: dict[str, int] = {}
        macs_by_engine: dict[str, int] = {}
        engine_by_op: dict[str, str] = {}
        for result in results:
            for key, value in result.busy_ps_by_resource.items():
                busy[key] = busy.get(key, 0) + value
            for space, sides in result.memory_bytes_by_space.items():
                bucket = memory.setdefault(space, {"read": 0, "write": 0})
                for side, value in sides.items():
                    bucket[side] = bucket.get(side, 0) + value
            for source, target in (
                (result.dram3d_read_bytes_by_class, reads),
                (result.dram3d_write_bytes_by_class, writes),
                (result.gemm_macs_by_engine, macs_by_engine),
            ):
                for key, value in source.items():
                    target[key] = target.get(key, 0) + value
            macs_by_op.update(result.gemm_macs_by_op)
            engine_by_op.update(result.engine_by_op)
        return LLMDispatchResult(
            workload=workload_name, layer_index=-1,
            tokens=first.tokens, context=first.context,
            makespan_ps=sum(r.makespan_ps for r in results),
            busy_ps_by_resource=busy, memory_bytes_by_space=memory,
            dram3d_read_bytes_by_class=reads,
            dram3d_write_bytes_by_class=writes,
            gemm_macs=sum(r.gemm_macs for r in results),
            gemm_macs_by_op=macs_by_op,
            vector_elements=sum(r.vector_elements for r in results),
            executed_gemm_tiles=sum(r.executed_gemm_tiles for r in results),
            executed_vector_instructions=sum(
                r.executed_vector_instructions for r in results
            ),
            batch=first.batch, gemm_macs_by_engine=macs_by_engine,
            engine_by_op=engine_by_op,
            executed_d_engine_tasks=sum(
                r.executed_d_engine_tasks for r in results
            ),
        )

    def _run_full_phase(
        self, workload: WorkloadIR, workload_name: str
    ) -> LLMDispatchResult:
        if not self._full_traffic:
            raise ValueError(
                "full-phase execution requires layer_boundary or fused_decode"
            )
        scope_name = (
            "prefill_layer" if workload_name == "prefill_full" else "decode_step"
        )
        results = [self._run_layer(
            workload, -1, scope_name, op_id="embed",
        )]
        for layer in range(self.config.layers):
            results.append(self._run_layer(workload, layer, scope_name))
        for op_id in ("final_norm", "lm_head"):
            results.append(self._run_layer(
                workload, -1, scope_name, op_id=op_id,
            ))
        return self._combine_phase_results(results, workload_name)

    def run_prefill_full(self) -> LLMDispatchResult:
        """Isolated full prefill with explicit activation/static-weight traffic."""
        return self._run_full_phase(build_qwen3_prefill(self.config), "prefill_full")

    def run_decode_full(self, step: int) -> LLMDispatchResult:
        """One complete decode step, including embedding, norm and lm_head."""
        return self._run_full_phase(
            build_qwen3_decode_step(self.config, step), "decode_full"
        )

    def run_prefill_layer(self, layer_index: int = 0) -> LLMDispatchResult:
        """One decoder layer over ``config.prefill_len`` tokens (causal)."""
        return self._run_layer(
            build_qwen3_prefill(self.config), layer_index, "prefill_layer"
        )

    def run_decode_step(self, step: int, layer_index: int = 0) -> LLMDispatchResult:
        """One decode step (t=1) with context ``prefill_len + step``."""
        return self._run_layer(
            build_qwen3_decode_step(self.config, step), layer_index, "decode_step"
        )


@dataclass
class _LayerAccumulator:
    gemm_macs: int = 0
    gemm_macs_by_op: dict[str, int] = field(default_factory=dict)
    gemm_macs_by_engine: dict[str, int] = field(default_factory=dict)
    engine_by_op: dict[str, str] = field(default_factory=dict)
    executed_d_engine_tasks: int = 0
    vector_elements: int = 0
    executed_gemm_tiles: int = 0
    executed_vector_instructions: int = 0
    memory_bytes_by_space: dict[str, dict[str, int]] = field(default_factory=dict)
    dram3d_read: dict[str, int] = field(default_factory=dict)
    dram3d_write: dict[str, int] = field(default_factory=dict)

    def add_space(self, space: MemorySpace, size_bytes: int, is_write: bool) -> None:
        bucket = self.memory_bytes_by_space.setdefault(
            space.value, {"read": 0, "write": 0}
        )
        bucket["write" if is_write else "read"] += size_bytes

    def add_dram3d(self, traffic_class: str, size_bytes: int, is_write: bool) -> None:
        target = self.dram3d_write if is_write else self.dram3d_read
        target[traffic_class] = target.get(traffic_class, 0) + size_bytes
        self.add_space(MemorySpace.DRAM3D, size_bytes, is_write)
