"""Multi-core joint resource graph: per-core PE/vector/local-DMA + shared bus/SRAM.

The resource graph instantiates ``num_cores`` identical cores, each with a PE
array, a vector pipeline, a local DMA (GlobalSRAM/wbuf → LocalSRAM staging),
and a private local SRAM.  A single global **system DMA** moves activations
between off-chip and the shared global SRAM via a credit-based shared bus
(``CreditNoC`` modeling a single-hop interconnect, not a network-on-chip).
Static weights bypass the system DMA entirely: in 3D they land directly in
the per-cluster weight buffer via hybrid bonding; in 2D they share the system
DMA path with activations.  This topology exposes four independent bottleneck
surfaces:

* **system DMA** — global ``max_outstanding`` / ``burst_bytes`` / ``queue_depth``.
* **local DMA** — per-core ``max_outstanding`` / ``burst_bytes`` / ``queue_depth``.
* **shared bus** — ``credits`` (in-flight request cap on the global-SRAM port).
* **global SRAM** — shared ``num_banks`` / ``bank_queue_depth`` / ``latency_ps``.

The off-chip ``MemoryRouter`` (HB-WMEM / LPDDR5) is *not* part of this path;
the global SRAM models the aggregate memory-access latency.  Byte accounting
by memory space is preserved by the dispatcher via ``accumulator.add_space_bytes``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tvsim_core.arch.dma import DMAEngine
from tvsim_core.arch.noc import CreditNoC
from tvsim_core.arch.pe_backends import EventDrivenPEBackend
from tvsim_core.arch.register_file import RegisterFile
from tvsim_core.arch.sram import BankedSRAM
from tvsim_core.arch.vector_pipeline import VectorPipeline


_DTYPE_MULTIPLIER = {
    "int8": 1.0,
    # Native full-rate BF16 array (option B, 2026-09-23): the platform
    # silicon is the LLMCompass fp16-calibrated full-rate array, so BF16
    # sustains 1 MAC/PE/cycle at 1 GHz (silicon-proven: A100 7nm @1.41 GHz,
    # TPUv4 7nm @~1.05 GHz). The earlier composed half-rate BF16 mode
    # (multiplier 2.0) is superseded.
    "bf16": 1.0,
}


@dataclass(frozen=True)
class ResourceGraphConfig:
    """Configuration for the 8-core joint resource graph."""

    num_cores: int = 8
    pe_rows: int = 64
    pe_cols: int = 64
    pe_instances_per_core: int = 1
    cycle_ps: int = 1_000
    pe_issue_queue_depth: int = 4
    pe_completion_queue_depth: int = 4
    vector_queue_depth: int = 16
    dtype: str = "int8"
    retain_event_history: bool = True

    # Shared global SRAM (terminal memory stage)
    sram_capacity_bytes: int = 8 * 1024 * 1024
    sram_num_banks: int = 16
    sram_latency_ps: int = 8
    sram_bank_queue_depth: int = 16
    sram_interleave_bytes: int = 256

    # Shared bus (credit-based single-hop interconnect to global SRAM).
    noc_credits: int = 16
    noc_latency_ps: int = 10
    # Zero leaves link serialization disabled for a generic synthetic graph.
    # Hardware-derived graphs always set this from the profile bandwidth/width.
    noc_link_bytes_per_cycle: int = 0

    # Global system DMA (off-chip ↔ global SRAM, single instance for the chip).
    # High outstanding/queue to avoid serializing 8 cores' traffic through one
    # engine; large burst to keep event count tractable at workload scale.
    system_dma_burst_bytes: int = 65536
    system_dma_max_outstanding: int = 64
    system_dma_queue_depth: int = 64

    # Per-core local DMA (global SRAM / weight buffer → local SRAM).
    # Burst size is configurable: 64B models a physical cacheline flit (the
    # value cited in the manuscript), 1024B is the production-run default
    # that aggregates a bus transaction to avoid per-flit event blow-up at
    # workload scales beyond a few thousand tokens.
    dma_burst_bytes: int = 65536
    dma_max_outstanding: int = 8
    dma_queue_depth: int = 4

    # Per-core local SRAM (private to each core, staging between global SRAM and RF)
    local_sram_capacity_bytes: int = 256 * 1024
    local_sram_num_banks: int = 8
    local_sram_latency_ps: int = 4
    local_sram_bank_queue_depth: int = 8
    local_sram_interleave_bytes: int = 128

    # Per-core D engine (MAC-tree GEMV, PD-separated profiles only).
    # 0 disables the D engine entirely (homogeneous profiles, default).
    d_engine_mac_lanes: int = 0
    # Result latency of the fully pipelined MAC tree. Input occupancy is
    # ceil(macs/lanes); later tasks overlap with this latency.
    d_engine_pipeline_latency_cycles: int = 6
    d_engine_queue_depth: int = 64

    # Per-core register file
    rf_num_registers: int = 32
    rf_register_bits: int = 2048
    rf_read_ports: int = 2
    rf_write_ports: int = 1
    rf_max_outstanding: int = 8

    @classmethod
    def from_hardware_config(
        cls,
        hw: Any,
        *,
        num_cores: int | None = None,
        dtype: str = "bf16",
        dma_burst_bytes: int = 65536,
    ) -> "ResourceGraphConfig":
        """Build a ResourceGraphConfig from a HardwareConfig (tvsim_core/inputs).

        Reads global SRAM (capacity/banks/latency/interleave), per-core
        local SRAM (capacity/banks/latency/interleave), and RF parameters
        from the hardware profile so that the resource graph stays
        consistent with the selected modeled-ASIC hardware profile.
        """
        nc = num_cores if num_cores is not None else int(hw.cores)
        # Vector register file spec lives under compute.vector_units in the JSON;
        # HardwareConfig does not expose it as a property yet, so read the dict.
        vu = hw.compute.get("vector_units", {}) if isinstance(hw.compute, dict) else {}
        rf_regs = int(vu.get("vector_registers_total", 32)) if isinstance(vu, dict) else 32
        rf_bits = int(vu.get("vlen_bits", 2048)) if isinstance(vu, dict) else 2048
        noc = hw.noc if isinstance(hw.noc, dict) else {}
        noc_credits = max(
            1,
            int(noc.get("virtual_channels", 1))
            * int(noc.get("buffer_depth_flits", 1)),
        )
        noc_latency_ps = int(
            (int(noc.get("router_latency_cycles", 0))
             + int(noc.get("link_latency_cycles", 0)))
            * (1e12 / hw.clock_hz)
        )
        noc_bandwidth_gbs = float(noc.get("bandwidth_gbs", 0) or 0)
        noc_link_bytes_per_cycle = max(
            1,
            int(
                noc_bandwidth_gbs * 1e9 / hw.clock_hz
                if noc_bandwidth_gbs
                else int(noc.get("link_width_bits", 128)) / 8
            ),
        )
        return cls(
            num_cores=nc,
            pe_rows=int(hw.array_rows),
            pe_cols=int(hw.array_cols),
            pe_instances_per_core=hw.p_arrays_per_core,
            cycle_ps=int(1e12 / hw.clock_hz),
            dtype=dtype,
            # Global SRAM — one shared instance for the whole chip.
            sram_capacity_bytes=hw.global_sram_mb * 1024 * 1024,
            sram_num_banks=max(1, hw.global_sram_physical_subbanks),
            sram_latency_ps=hw.global_sram_read_latency_ps,
            sram_bank_queue_depth=max(4, hw.global_sram_physical_subbanks // 2),
            sram_interleave_bytes=256,
            # Per-core local SRAM — one private instance per core.
            local_sram_capacity_bytes=hw.local_sram_capacity_bytes,
            local_sram_num_banks=hw.local_sram_banks,
            local_sram_latency_ps=hw.local_sram_read_latency_ps,
            local_sram_bank_queue_depth=hw.local_sram_banks * 2,
            local_sram_interleave_bytes=hw.local_sram_interleave_bytes,
            # D engine — PD-separated profiles carry one MAC tree per core;
            # homogeneous profiles leave it disabled (0).
            d_engine_mac_lanes=hw.d_engine_mac_lanes_per_core,
            d_engine_pipeline_latency_cycles=hw.d_engine_pipeline_latency_cycles,
            # RF — from vector register file spec.
            rf_num_registers=rf_regs,
            rf_register_bits=rf_bits,
            noc_credits=noc_credits,
            noc_latency_ps=noc_latency_ps,
            noc_link_bytes_per_cycle=noc_link_bytes_per_cycle,
            # The caller chooses physical-burst or aggregated simulation granularity.
            system_dma_burst_bytes=dma_burst_bytes,
            dma_burst_bytes=dma_burst_bytes,
        )

    def __post_init__(self) -> None:
        if self.num_cores <= 0:
            raise ValueError("num_cores must be positive")
        if min(
            self.pe_rows,
            self.pe_cols,
            self.pe_instances_per_core,
            self.cycle_ps,
            self.pe_issue_queue_depth,
            self.pe_completion_queue_depth,
            self.vector_queue_depth,
        ) <= 0:
            raise ValueError("PE/vector parameters must be positive")
        if self.dtype not in _DTYPE_MULTIPLIER:
            raise ValueError(f"dtype must be one of {sorted(_DTYPE_MULTIPLIER)}")
        if self.sram_capacity_bytes <= 0 or self.sram_num_banks <= 0:
            raise ValueError("SRAM capacity and banks must be positive")
        if self.sram_latency_ps < 0 or self.sram_bank_queue_depth <= 0:
            raise ValueError("SRAM latency / queue depth must be non-negative / positive")
        if (
            self.noc_credits <= 0
            or self.noc_latency_ps < 0
            or self.noc_link_bytes_per_cycle < 0
        ):
            raise ValueError("NoC credits must be positive, latency non-negative")
        if self.dma_burst_bytes <= 0 or self.dma_max_outstanding <= 0 or self.dma_queue_depth <= 0:
            raise ValueError("DMA sizing parameters must be positive")
        # Physical-flit modeling uses dma_burst_bytes <= sram_interleave_bytes
        # (one burst fits one bank stripe).  Production runs may aggregate to a
        # coarser burst (> interleave); BankedSRAM handles cross-bank bursts
        # via _accept_cross_bank, so this is permitted but changes the timing
        # granularity from per-flit to per-transaction.

    @property
    def body_cycle_multiplier(self) -> float:
        return _DTYPE_MULTIPLIER[self.dtype]


@dataclass
class Core:
    """One compute core: PE + vector + local DMA + local SRAM + register file.

    ``local_dma`` stages data from the shared global SRAM (or the cluster
    weight buffer in 3D) into the private local SRAM.  ``d`` is the MAC-tree
    D engine (PD-separated profiles only; ``None`` on homogeneous profiles).
    P and D are independent resources and may run concurrently.
    """

    index: int
    pe: EventDrivenPEBackend
    vector: VectorPipeline
    local_dma: DMAEngine
    local_sram: BankedSRAM
    rf: RegisterFile
    d: "DEngine | None" = None

    @property
    def name(self) -> str:
        return f"core{self.index}"

class ResourceGraph:
    """Instantiated multi-core resource graph ready for registration into an EventKernel."""

    def __init__(self, config: ResourceGraphConfig) -> None:
        self.config = config
        self.global_sram = BankedSRAM(
            name="rg_global_sram",
            capacity_bytes=config.sram_capacity_bytes,
            num_banks=config.sram_num_banks,
            latency_ps=config.sram_latency_ps,
            bank_queue_depth=config.sram_bank_queue_depth,
            interleave_bytes=config.sram_interleave_bytes,
        )
        self.noc = CreditNoC(
            name="noc",
            downstream=self.global_sram,
            credits=config.noc_credits,
            latency_ps=config.noc_latency_ps,
            link_bytes_per_cycle=config.noc_link_bytes_per_cycle,
            cycle_ps=config.cycle_ps,
        )
        self.system_dma_channels: list[DMAEngine] = [
            DMAEngine(
                name=f"system_dma_ch{i}",
                downstream=self.noc,
                burst_bytes=config.system_dma_burst_bytes,
                max_outstanding=config.system_dma_max_outstanding,
                queue_depth=config.system_dma_queue_depth,
            )
            for i in range(config.num_cores)
        ]
        self.cores: list[Core] = []
        element_bytes = 1 if config.dtype == "int8" else 2
        for i in range(config.num_cores):
            pe = EventDrivenPEBackend(
                rows=config.pe_rows,
                cols=config.pe_cols,
                cycle_ps=config.cycle_ps,
                issue_queue_depth=config.pe_issue_queue_depth,
                completion_queue_depth=config.pe_completion_queue_depth,
                name=f"pe_core{i}",
                body_cycle_multiplier=config.body_cycle_multiplier,
                element_bytes=element_bytes,
                retain_history=config.retain_event_history,
                instances=config.pe_instances_per_core,
            )
            vector = VectorPipeline(
                name=f"vector_core{i}",
                cycle_ps=config.cycle_ps,
                queue_depth=config.vector_queue_depth,
                element_bytes=element_bytes,
                max_in_flight=4,
                retain_history=config.retain_event_history,
            )
            local_sram = BankedSRAM(
                name=f"local_sram_core{i}",
                capacity_bytes=config.local_sram_capacity_bytes,
                num_banks=config.local_sram_num_banks,
                latency_ps=config.local_sram_latency_ps,
                bank_queue_depth=config.local_sram_bank_queue_depth,
                interleave_bytes=config.local_sram_interleave_bytes,
            )
            local_dma = DMAEngine(
                name=f"local_dma_core{i}",
                downstream=local_sram,
                burst_bytes=config.dma_burst_bytes,
                max_outstanding=config.dma_max_outstanding,
                queue_depth=config.dma_queue_depth,
            )
            rf = RegisterFile(
                name=f"rf_core{i}",
                num_registers=config.rf_num_registers,
                register_bits=config.rf_register_bits,
                num_read_ports=config.rf_read_ports,
                num_write_ports=config.rf_write_ports,
                cycle_ps=config.cycle_ps,
                max_outstanding=config.rf_max_outstanding,
            )
            d_engine = None
            if config.d_engine_mac_lanes > 0:
                from tvsim_core.arch.d_engine import DEngine

                d_engine = DEngine(
                    name=f"d_engine_core{i}",
                    mac_lanes=config.d_engine_mac_lanes,
                    cycle_ps=config.cycle_ps,
                    pipeline_latency_cycles=config.d_engine_pipeline_latency_cycles,
                    queue_depth=config.d_engine_queue_depth,
                )
            self.cores.append(Core(index=i, pe=pe, vector=vector, local_dma=local_dma,
                                  local_sram=local_sram, rf=rf, d=d_engine))

    @property
    def num_cores(self) -> int:
        return len(self.cores)

    def register(self, kernel: Any) -> None:
        """Register all event-producing components into the kernel.

        The shared global SRAM is named ``rg_global_sram`` to avoid colliding
        with ``memory_router``'s ``GlobalSRAM`` backend (``global_sram``), which
        owns the off-chip-to-GlobalSRAM read and write bandwidth model.
        """

        kernel.register(self.global_sram)
        kernel.register(self.noc)
        for ch in self.system_dma_channels:
            kernel.register(ch)
        for core in self.cores:
            core.pe.register(kernel)
            kernel.register(core.vector)
            kernel.register(core.local_dma)
            kernel.register(core.local_sram)
            kernel.register(core.rf)
            if core.d is not None:
                kernel.register(core.d)

    def snapshot(self) -> dict[str, Any]:
        return {
            "num_cores": self.num_cores,
            "global_sram": self.global_sram.snapshot(),
            "noc": self.noc.snapshot(),
            "system_dma_channels": [
                channel.snapshot() for channel in self.system_dma_channels
            ],
            "cores": [
                {
                    "index": core.index,
                    "pe": core.pe.snapshot(),
                    "vector": core.vector.snapshot(),
                    "local_dma": core.local_dma.snapshot(),
                    **({"d_engine": core.d.snapshot()} if core.d is not None else {}),
                }
                for core in self.cores
            ],
        }

    def per_core_busy_ps(self) -> list[dict[str, int]]:
        """Return per-core busy time for each resource."""

        result = []
        for core in self.cores:
            pe_busy = core.pe.busy_ps
            vec_busy = core.vector.busy_ps
            result.append(
                {
                    "pe": pe_busy,
                    "vector": vec_busy,
                    "dma_active": len(core.local_dma._active),
                    **({"d_engine": core.d.busy_ps} if core.d is not None else {}),
                }
            )
        return result
