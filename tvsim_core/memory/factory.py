"""Factories for explicitly selected HB-WMEM and LPDDR5 backends."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tvsim_core.memory.dma import DMAEngine
from tvsim_core.memory.fixed_latency import FixedLatencyMemory
from tvsim_core.memory.bandwidth_modeled import BandwidthQueuedMemory
from tvsim_core.memory.global_sram import GlobalSRAM
from tvsim_core.memory.hb_wmem_analytical import HBWMEMAnalyticalBackend
from tvsim_core.memory.hb_wmem_hbm3_proxy import HBM3ProxyBackend, create_hbm3_proxy_simulation
from tvsim_core.memory.interface import MemoryPort, MemorySpace
from tvsim_core.memory.ramulator import RamulatorMemory, create_public_lpddr5_simulation


def _maybe_wrap_dma(name: str, backend: MemoryPort) -> MemoryPort:
    """Wrap a Ramulator backend with a burst-splitting DMA engine.

    The wrapper gets a distinct name so both the DMA engine and the underlying
    Ramulator memory can be registered as separate event-kernel components.
    """

    if isinstance(backend, RamulatorMemory):
        transaction_bytes = getattr(backend.simulation, "transaction_bytes", None)
        if transaction_bytes is not None:
            return DMAEngine(f"{name}_dma", backend, transaction_bytes)
    return backend


def _space_value(value: int | Mapping[MemorySpace | str, int], space: MemorySpace) -> int:
    if isinstance(value, Mapping):
        normalized = {MemorySpace(key): item for key, item in value.items()}
        try:
            return int(normalized[space])
        except KeyError as error:
            raise ValueError(f"missing value for {space.value}") from error
    return int(value)


def create_memory_backends(
    *,
    hb_wmem_backend: str = "fixed",
    lpddr5_backend: str = "fixed",
    fixed_latency_ps: int | Mapping[MemorySpace | str, int] = 0,
    max_outstanding: int | Mapping[MemorySpace | str, int] = 1,
    memory_cycle_ps: int = 1250,
    lpddr5_simulation: Any | None = None,
    hb_wmem_simulation: Any | None = None,
    hb_wmem_hbm3_proxy: bool = False,
    bandwidth_bytes_per_ps: float | Mapping[MemorySpace | str, float | None] | None = None,
    sram_capacity_bytes: int = 40 * 1024 * 1024,
    sram_bandwidth_bytes_per_ps: float = 1.0,
    sram_read_latency_ps: int = 1000,
    sram_write_latency_ps: int = 1000,
    sram_max_outstanding: int = 128,
    row_buffer: bool = False,
    row_size_bytes: int = 2048,
    num_banks: int = 16,
    row_miss_penalty_ps: int = 37500,
    transaction_bytes: int = 32,
    column_gap_ps: int = 2500,
    lpddr5_capacity_bytes: int | None = None,
    lpddr5_resident_bytes: int = 0,
    dram3d_backend: str | None = None,
    dram3d_tier_scales: tuple[float, ...] | None = None,
    dram3d_retain_history: bool = True,
    dram3d_max_outstanding: int | None = None,
    # Step 2 (G10): vertical-channel shared-interface limiters on the 3D-DRAM
    # backends; False = transparent limiters (per-die-independent-IO A/B arm).
    dram3d_interface_aggregation: bool = True,
    # PD-separated data path (stage P-C): per-core vertical bundles replace
    # the tiered DRAM3D port, and a per-core scratchpad array replaces the
    # shared global-SRAM staging level.  All parameters come from the PD
    # hardware profile via the caller.
    pd_data_path: bool = False,
    pd_cores: int = 0,
    pd_scratchpad_capacity_bytes: int = 0,
    pd_scratchpad_bandwidth_gbs: float = 0.0,
    pd_scratchpad_latency_ps: int = 0,
    pd_scratchpad_max_outstanding: int = 128,
    pd_bundle_stripe_bytes: int = 0,
    pd_channels_per_core: int = 8,
    pd_bundle_capacity_bytes: int = 4 * 1024**3,
    # Stage P31: merge the 128 bundle slice sims into 4 per-die 64-channel
    # sims (C++ range channel mapper + per-pair masked ticking); timing is
    # bit-identical to the 128-sim mode.
    pd_bundle_merged: bool = False,
    # Stage P-F: on-chip NoC (shared mesh) + per-core P<->D links.
    pd_noc_bandwidth_gbs: float = 0.0,
    pd_noc_latency_ps: int = 0,
    pd_link_bandwidth_gbs: float = 0.0,
    pd_link_latency_ps: int = 0,
) -> dict[MemorySpace, MemoryPort]:
    """Build HB-WMEM, LPDDR5, and GLOBAL_SRAM memory backends.

    ``bandwidth_bytes_per_ps`` adds a bandwidth ceiling to the ``fixed``
    backend's HB-WMEM and LPDDR5 ports. When provided (per-space or scalar),
    large transfers incur ``max(latency_ps, size_bytes / bandwidth)`` instead
    of pure fixed latency.

    ``sram_*`` parameters configure the on-chip GLOBAL_SRAM staging backend.

    ``dram3d_backend="ramulator_tiered"`` adds the tiered 3D-DRAM stack
    (one Ramulator2 simulation per die, Tasa-anchored timing, per-die
    thermal-derating scale factors) as the ``DRAM3D`` memory space.
    """

    hb_wmem_backend = hb_wmem_backend.strip().lower()
    lpddr5_backend = lpddr5_backend.strip().lower()

    if hb_wmem_backend not in {"fixed", "analytical", "hbm3_proxy"}:
        raise ValueError(f"unsupported hb_wmem_backend: {hb_wmem_backend}")
    if lpddr5_backend not in {"fixed", "ramulator"}:
        raise ValueError(f"unsupported lpddr5_backend: {lpddr5_backend}")

    def _bw_value(space: MemorySpace) -> float | None:
        if bandwidth_bytes_per_ps is None:
            return None
        if isinstance(bandwidth_bytes_per_ps, Mapping):
            normalized = {MemorySpace(k): v for k, v in bandwidth_bytes_per_ps.items()}
            return normalized.get(space)
        return float(bandwidth_bytes_per_ps)

    def fixed(space: MemorySpace) -> FixedLatencyMemory | BandwidthQueuedMemory:
        name = "hb_wmem" if space is MemorySpace.HB_WMEM else "lpddr5"
        bw = _bw_value(space)
        if bw is not None:
            kwargs: dict[str, Any] = {
                "bandwidth_bytes_per_ps": bw,
                "max_outstanding": _space_value(max_outstanding, space),
            }
            if row_buffer:
                kwargs.update(
                    row_size_bytes=row_size_bytes,
                    num_banks=num_banks,
                    row_miss_penalty_ps=row_miss_penalty_ps,
                    transaction_bytes=transaction_bytes,
                    column_gap_ps=column_gap_ps,
                )
            if space is MemorySpace.LPDDR5 and lpddr5_capacity_bytes is not None:
                kwargs["capacity_bytes"] = lpddr5_capacity_bytes
                kwargs["resident_bytes"] = lpddr5_resident_bytes
            return BandwidthQueuedMemory(name, _space_value(fixed_latency_ps, space), **kwargs)
        return FixedLatencyMemory(
            name,
            _space_value(fixed_latency_ps, space),
            _space_value(max_outstanding, space),
        )

    sram = GlobalSRAM(
        name="global_sram",
        capacity_bytes=sram_capacity_bytes,
        bandwidth_bytes_per_ps=sram_bandwidth_bytes_per_ps,
        read_latency_ps=sram_read_latency_ps,
        write_latency_ps=sram_write_latency_ps,
        max_outstanding=sram_max_outstanding,
    )

    def make_offchip_backend(space: MemorySpace, backend_name: str) -> MemoryPort:
        if backend_name == "fixed":
            return fixed(space)
        if backend_name == "analytical":
            # Analytical HB-WMEM: bandwidth-modeled with public parameters.
            return HBWMEMAnalyticalBackend(
                "hb_wmem_analytical",
                _space_value(fixed_latency_ps, space),
                bandwidth_bytes_per_ps=_bw_value(space) or 1.0,
                max_outstanding=_space_value(max_outstanding, space),
            )
        if backend_name == "hbm3_proxy":
            if not hb_wmem_hbm3_proxy:
                raise ValueError("HB-WMEM via HBM3 must be explicitly enabled and labeled as a proxy")
            simulation = hb_wmem_simulation or create_hbm3_proxy_simulation()
            return _maybe_wrap_dma(
                "hb_wmem_hbm3_proxy",
                HBM3ProxyBackend(
                    "hb_wmem_hbm3_proxy",
                    simulation,
                    memory_cycle_ps=memory_cycle_ps,
                ),
            )
        if backend_name == "ramulator":
            if space is not MemorySpace.LPDDR5:
                raise ValueError("ramulator backend is only valid for LPDDR5")
            return _maybe_wrap_dma(
                "lpddr5",
                RamulatorMemory(
                    "lpddr5",
                    lpddr5_simulation or create_public_lpddr5_simulation(),
                    memory_cycle_ps=memory_cycle_ps,
                    technology="LPDDR5",
                ),
            )
        raise ValueError(f"unexpected backend_name: {backend_name}")

    spaces: dict[MemorySpace, MemoryPort] = {
        MemorySpace.HB_WMEM: make_offchip_backend(MemorySpace.HB_WMEM, hb_wmem_backend),
        MemorySpace.LPDDR5: make_offchip_backend(MemorySpace.LPDDR5, lpddr5_backend),
    }
    if not pd_data_path:
        spaces[MemorySpace.GLOBAL_SRAM] = sram
    if dram3d_backend is not None:
        if dram3d_backend == "ramulator_tiered":
            from tvsim_core.memory.dram3d import create_tiered_dram3d

            spaces[MemorySpace.DRAM3D] = create_tiered_dram3d(
                tier_scales=dram3d_tier_scales,
                retain_history=dram3d_retain_history,
                max_outstanding=dram3d_max_outstanding,
                interface_aggregation=dram3d_interface_aggregation,
            )
        elif dram3d_backend == "hbm3_tiered":
            # Paired HBM3 baseline (gpu_hbm3_baseline.json): 4 x 16 GB
            # stacks behind the same flat address contract; thermal tier
            # scales do not apply.
            if dram3d_tier_scales is not None:
                raise ValueError("tier scales are 3D-DRAM-only")
            from tvsim_core.memory.hbm3_stack import create_tiered_hbm3

            spaces[MemorySpace.DRAM3D] = create_tiered_hbm3(
                retain_history=dram3d_retain_history,
                max_outstanding=dram3d_max_outstanding,
            )
        elif dram3d_backend == "dram3d_bundles":
            # PD-separated data path: per-core vertical channels (8 vertical
            # channels per core, each a 4-die slice sharing one 64 GB/s
            # interface), no shared global staging level.
            from tvsim_core.memory.dram3d_bundles import create_bundle_dram3d

            stripe_kwargs = (
                {"stripe_bytes": pd_bundle_stripe_bytes}
                if pd_bundle_stripe_bytes
                else {}
            )
            spaces[MemorySpace.DRAM3D] = create_bundle_dram3d(
                cores=pd_cores,
                tier_scales=dram3d_tier_scales,
                retain_history=dram3d_retain_history,
                max_outstanding=dram3d_max_outstanding,
                merged=pd_bundle_merged,
                interface_aggregation=dram3d_interface_aggregation,
                channels_per_core=pd_channels_per_core,
                bundle_capacity_bytes=pd_bundle_capacity_bytes,
                **stripe_kwargs,
            )
        else:
            raise ValueError(f"unsupported dram3d_backend: {dram3d_backend}")
    if pd_data_path:
        from tvsim_core.memory.scratchpad_array import ScratchpadArray

        spaces[MemorySpace.CORE_SCRATCHPAD] = ScratchpadArray(
            "core_scratchpads",
            num_ports=pd_cores,
            port_capacity_bytes=pd_scratchpad_capacity_bytes,
            port_bandwidth_gbs=pd_scratchpad_bandwidth_gbs,
            port_latency_ps=pd_scratchpad_latency_ps,
            port_max_outstanding=pd_scratchpad_max_outstanding,
        )
        # Stage P-F: shared mesh NoC (x distribution / K-partition partial
        # reduction) as a bandwidth+latency terminal port — the same idiom
        # as GlobalSRAM/ScratchpadArray; CreditNoC is a point-to-point
        # forwarder to a downstream memory port and does not fit a
        # terminal redistribution sink.  Capacity is audit-only (flow
        # model): transfers never resident.
        spaces[MemorySpace.NOC] = GlobalSRAM(
            name="pd_noc",
            capacity_bytes=1 << 40,
            bandwidth_bytes_per_ps=pd_noc_bandwidth_gbs / 1e3,
            read_latency_ps=pd_noc_latency_ps,
            write_latency_ps=pd_noc_latency_ps,
            max_outstanding=sram_max_outstanding,
        )
        # Per-core P<->D dedicated links: 32 independent 128 B/cycle
        # ports; crossings fan out over the array (share i -> port i is
        # the physical per-core link).
        spaces[MemorySpace.PD_LINK] = ScratchpadArray(
            "pd_links",
            num_ports=pd_cores,
            port_capacity_bytes=1 << 40,
            port_bandwidth_gbs=pd_link_bandwidth_gbs,
            port_latency_ps=pd_link_latency_ps,
            port_max_outstanding=pd_scratchpad_max_outstanding,
        )
    return spaces

# LPDDR5-6400 x16 single-channel spec used to seed the row-buffer model.
# peak BW = 6400 MT/s × 16 bit / 8 = 12.8 GB/s (NOT 25.6; MT/s already
# accounts for DDR). 16 banks (4 BG × 4), 2 KB rows, nRCD=nRP=15 cyc,
# nCL=17, nBL=2, nCCDS=2 → column gap 2.5 ns.
LPDDR5_6400_ROW_BUFFER_SPEC = {
    "row_size_bytes": 2048,
    "num_banks": 16,
    "row_miss_penalty_ps": 37500,   # (nRP + nRCD) × tCK = 30 × 1250 ps
    "transaction_bytes": 32,
    "column_gap_ps": 2500,          # nCCDS × tCK = 2 × 1250 ps
}


def lpddr5_peak_bandwidth_bytes_per_ps(rate_mtps: int = 6400, channel_width_bits: int = 16) -> float:
    """Peak bytes/ps for an LPDDR5 channel (MT/s already includes DDR)."""
    return rate_mtps * 1e6 * channel_width_bits / 8 / 1e12
