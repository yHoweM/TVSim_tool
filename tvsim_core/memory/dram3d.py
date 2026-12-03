"""Thermally tiered 3D-DRAM backend for the HB-stacked LLM-serving platform.

Physical contract (tvsim_core/inputs/hardware_config/dram3d_stack.json and the
2026-10-20 vertical-channel freeze, sixth/seventh revision headers, gate G10):
- 4 DRAM dies hybrid-bonded on the logic die; a CHANNEL is a vertical slice
  across all 4 dies: 4 segments of 128 MiB = 512 MiB per channel, one shared
  1024-pin interface at 0.5 Gbps/pin (64 GB/s) per channel.  Dies multiply
  CAPACITY, never bandwidth: 128 vertical channels give 8.192 TB/s and
  64 GiB aggregate.
- Per-die-segment timing follows the Tasa (ICCAD'25) injected-DRAM parameter
  set (tRCD 16.4 ns / tRAS 33.6 / tRP 11.7 / tRC 45.3 / tCL 1.7) expressed
  at tCK = 2 ns (500 MHz pin rate).
- Thermal tiering: dies farther from the cold plate run hotter; the paper's
  mechanism derates per-die timing/refresh with temperature. This module
  carries the tier as a per-die timing scale factor (default 1.0); the
  HotSpot feedback loop that sets the factors is P3' work.

Implementation: one Ramulator2 simulation per die (LPDDR5 protocol class with
an injected org/timing preset), address-routed by die-range.  Each die sim
carries one controller per vertical-channel SEGMENT (128 MiB); the shared
64 GB/s interface of each vertical channel is modeled by a token-bucket
``VerticalChannelLimiter`` (tvsim_core/memory/vertical_channel.py) inserted
between the DMA engine and the per-die Ramulator wrapper.  DMA burst
splitting wraps each die so arbitrary transfer sizes are accepted.

RETIRED organization (kept for Step-1 evidence reproducibility, do not use
for new runs): the pre-2026-10-20 contract assumed per-die independent I/O
(64 channels of 256 MiB per die, each with its own 64 GB/s interface,
16.384 TB/s aggregate).  That assumption implied 262,144 HB pins and was
retired in favour of the ATLAS/TASA vertical-channel convention
(131,072 pins); ``DRAM3D_ORG_PRESET`` below is the archival org preset.
"""

from __future__ import annotations

from typing import Any

from tvsim_core.memory.dma import DMAEngine
from tvsim_core.memory.interface import MemoryPort, MemoryRequest
from tvsim_core.memory.ramulator import RamulatorMemory


# ---------------------------------------------------------------------------
# Ramulator2 preset injection
# ---------------------------------------------------------------------------

# Per-channel organization: 16 GiB per die / 64 channels = 256 MiB = 2048 Mib
# per channel. 8 banks (2 bank groups x 4), 512 rows x 512 columns x 1024 dq
# x 8 banks = 2048 Mib exactly.
#
# RETIRED 2026-10-20 (vertical-channel freeze, gate G10): this preset encodes
# the per-die-independent-IO organization (each die owns its channels'
# bandwidth).  Retained only so Step-1 evidence remains reproducible; new
# construction uses DRAM3D_VCH_ORG_PRESET.
DRAM3D_ORG_PRESET = "DRAM3D_16GiBdie_x1024"
_DRAM3D_ORG = {
    "density": 2048,
    "dq": 1024,
    "channel_width": 1024,
    "rank": 1,
    "bankgroup": 2,
    "bank": 4,
    "row": 512,
    "column": 512,
}

# Vertical-channel organization (Step 2, 2026-10-20 freeze): one controller
# models one die SEGMENT of a vertical channel.  1024 Mib = 128 MiB per
# segment (256 rows x 512 columns x 1024 dq x 8 banks x 1 rank); 4 segments
# (one per die) form one 512 MiB vertical channel sharing a single 64 GB/s
# interface (enforced by VerticalChannelLimiter, not by this preset).
DRAM3D_VCH_ORG_PRESET = "DRAM3D_VCHseg_128MiB_x1024"
_DRAM3D_VCH_ORG = {
    "density": 1024,
    "dq": 1024,
    "channel_width": 1024,
    "rank": 1,
    "bankgroup": 2,
    "bank": 4,
    "row": 256,
    "column": 512,
}

# Base timing: Tasa ICCAD'25 injected-DRAM values at tCK = 2 ns.
# nRCD=ceil(16.4/2)=9, nRAS=ceil(33.6/2)=17, nRP=ceil(11.7/2)=6,
# nRC=ceil(45.3/2)=23 (>= nRAS+nRP), nCL=ceil(1.7/2)=1.
_DRAM3D_BASE_TIMING_NS = {
    "tRCD": 16.4,
    "tRAS": 33.6,
    "tRP": 11.7,
    "tRC": 45.3,
    "tCL": 1.7,
}
TCK_PS = 2000
DRAM3D_CHANNELS_PER_DIE = 64  # RETIRED per-die-independent-IO organization
DRAM3D_DIE_CAPACITY_BYTES = 16 * 1024**3
DRAM3D_TRANSACTION_BYTES = 2048  # 1024-bit channel x BL16 / 8

# Vertical-channel organization (2026-10-20 freeze, gate G10): a channel is
# a 4-die vertical slice; dies multiply capacity, never bandwidth.
VERTICAL_CHANNEL_SEGMENT_BYTES = 128 * 1024**2  # one die segment (1024 Mib)
VERTICAL_CHANNEL_BYTES = 4 * VERTICAL_CHANNEL_SEGMENT_BYTES  # 512 MiB
VERTICAL_CHANNELS_PER_CORE = 8  # PD profile: 8 vertical channels per core
VERTICAL_BUNDLE_CAPACITY_BYTES = (
    VERTICAL_CHANNELS_PER_CORE * VERTICAL_CHANNEL_BYTES
)  # 4 GiB per core
DRAM3D_SEGMENTS_PER_DIE = 128  # 128 vertical channels machine-wide
VERTICAL_CHANNEL_BANDWIDTH_GBS = 64.0
VERTICAL_CHANNEL_BW_BYTES_PER_PS = VERTICAL_CHANNEL_BANDWIDTH_GBS / 1e3


def dram3d_timing_preset(tier_scale: float = 1.0) -> dict[str, Any]:
    """Tasa-anchored timing preset, optionally derated by a thermal tier.

    ``tier_scale`` multiplies the four array-timing knobs (tRCD/tRAS/tRP/tRC)
    and tCL; 1.0 reproduces the nominal Tasa operating point.

    Data-bus occupancy (P2''-cal): Ramulator2 charges one column access
    ``nBL_min`` CK on the data bus (JESD209-5B Table 330, BL/n_min).  One
    transaction here is 2048 B on a 1024-pin channel = 16 transfers/pin
    (BL16); at 500 MT/s and tCK = 2 ns that burst occupies the bus for
    16 / (500e6 * 2e-9) = 16 tCK.  The inherited LPDDR5_6400 value
    (nBL_min=2) is only consistent at 6400 MT/s and undercharged the bus
    8x (measured ~2.28 tCK/txn/channel vs the 16 tCK floor).  ``nBL_min``
    is therefore derived from transaction size, channel width, rate and
    tCK.  ``nBL_max`` is set equal: JEDEC's n_min/n_max asymmetry has no
    spec for this injected part, and nBL_max only enters the same-BG
    WR->RD turnaround.  Pin-rate occupancy is an I/O property and is NOT
    scaled by the thermal tier (the tier derates array timing only).
    """
    import ramulator

    base = dict(ramulator.dram.LPDDR5.timing_presets["LPDDR5_6400"])
    base["rate"] = 500
    base["tCK_ps"] = TCK_PS
    transfers_per_txn = DRAM3D_TRANSACTION_BYTES * 8 // 1024  # 1024-pin bus
    bus_occupancy_tck = -(-transfers_per_txn * 10**12 //
                          int(base["rate"] * 10**6 * TCK_PS))
    base["nBL_min"] = max(1, bus_occupancy_tck)
    base["nBL_max"] = max(1, bus_occupancy_tck)
    for key, ns in _DRAM3D_BASE_TIMING_NS.items():
        scaled_ps = int(round(ns * tier_scale * 1000))
        cycles = -(-scaled_ps // TCK_PS)  # ceil division, ps -> cycles
        base["n" + key[1:]] = max(1, cycles)
    # keep RC >= RAS + RP after scaling
    base["nRC"] = max(base["nRC"], base["nRAS"] + base["nRP"])
    return base


def _ensure_dram3d_presets(tier_scale: float) -> str:
    """Inject org + timing presets for one tier (idempotent).

    The preset dicts are mutated IN PLACE: rebinding the attribute to a new
    dict would orphan C++-side references held by already-constructed
    simulations (use-after-free when multiple tier scales coexist in one
    process).
    """
    import ramulator

    org_presets = ramulator.dram.LPDDR5.org_presets
    for preset_name, spec in (
        (DRAM3D_ORG_PRESET, _DRAM3D_ORG),
        (DRAM3D_VCH_ORG_PRESET, _DRAM3D_VCH_ORG),
    ):
        if preset_name not in org_presets:
            org_presets[preset_name] = dict(spec)

    tier_name = f"DRAM3D_TASA_x{tier_scale:.4f}"
    timing_presets = ramulator.dram.LPDDR5.timing_presets
    if tier_name not in timing_presets:
        timing_presets[tier_name] = dram3d_timing_preset(tier_scale)
    return tier_name


def create_dram3d_die_simulation(
    tier_scale: float = 1.0,
    channels_per_die: int = DRAM3D_SEGMENTS_PER_DIE,
    org_preset: str = DRAM3D_VCH_ORG_PRESET,
):
    """One Ramulator2 simulation for a single DRAM die.

    Under the vertical-channel organization each "channel" of this sim is one
    die segment (128 MiB, ``DRAM3D_VCH_ORG_PRESET``); the shared 64 GB/s
    interface of each vertical channel is enforced outside the sim by
    ``VerticalChannelLimiter``.  Pass ``org_preset=DRAM3D_ORG_PRESET`` only
    to reproduce the retired per-die-independent-IO Step-1 setup.
    """
    import ramulator

    tier_name = _ensure_dram3d_presets(tier_scale)
    frontend = ramulator.frontend.External(clock_ratio=1)
    dram = ramulator.dram.LPDDR5(
        org_preset=org_preset,
        timing_preset=tier_name,
        rank=1,
    )
    controllers = [
        ramulator.controller.LPDDR5(
            dram=dram,
            scheduler=ramulator.scheduler.FRFCFS(),
            refresh_manager=ramulator.refresh_manager.AllBank(),
            row_policy=ramulator.row_policy.Open(),
            addr_mapper=ramulator.addr_mapper.RoBaRaCoCh(),
        )
        for _ in range(channels_per_die)
    ]
    memory = ramulator.memory_system.GenericDRAM(
        clock_ratio=1,
        controllers=controllers,
        channel_mapper=ramulator.channel_mapper.CacheLineInterleave(),
    )
    return ramulator.Simulation(frontend, memory)


# ---------------------------------------------------------------------------
# Tiered multi-die memory port
# ---------------------------------------------------------------------------


class TieredDRAM3DMemory:
    """One logical 3D-DRAM port routing requests to per-die Ramulator sims.

    Address contract: a flat 64 GB address space, die = address //
    die_capacity_bytes; the die-local offset is forwarded. Requests must not
    straddle a die boundary (the DMA layer splits at transaction granularity
    far below the 16 GiB die size).
    """

    def __init__(
        self,
        name: str,
        die_backends: list[MemoryPort],
        *,
        die_capacity_bytes: int = DRAM3D_DIE_CAPACITY_BYTES,
        tier_scales: tuple[float, ...] | None = None,
    ) -> None:
        if not die_backends:
            raise ValueError("at least one die backend is required")
        if len({id(b) for b in die_backends}) != len(die_backends):
            raise ValueError("each die must have a distinct backend")
        self.name = name
        self.dies = list(die_backends)
        self.die_capacity_bytes = die_capacity_bytes
        self.tier_scales = tier_scales or tuple(1.0 for _ in die_backends)
        if len(self.tier_scales) != len(self.dies):
            raise ValueError("tier_scales must match the die count")

    @property
    def busy_ps(self) -> int:
        return sum(getattr(die, "busy_ps", 0) for die in self.dies)

    def die_for(self, address: int) -> int:
        die = address // self.die_capacity_bytes
        if die >= len(self.dies):
            raise ValueError(
                f"address {address} beyond {len(self.dies)}-die capacity"
            )
        return die

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        die = self.die_for(request.address)
        local = MemoryRequest(
            request_id=request.request_id,
            address=request.address % self.die_capacity_bytes,
            size_bytes=request.size_bytes,
            is_write=request.is_write,
            completion_token=request.completion_token,
            completion_target=request.completion_target,
            completion_kind=request.completion_kind,
            completion_payload=request.completion_payload,
            produce_completion_token=request.produce_completion_token,
            memory_space=request.memory_space,
        )
        return self.dies[die].try_accept(local, now_ps, kernel)

    def register_backends(self, kernel: Any) -> None:
        for die in self.dies:
            kernel.register(die)
            if hasattr(die, "register_backends"):
                die.register_backends(kernel)

    def collect_command_stats(self) -> None:
        for die in self.dies:
            # DMAEngine forwards unknown attributes to the wrapped
            # RamulatorMemory via __getattr__.
            collect = getattr(die, "collect_command_stats", None)
            if callable(collect):
                collect()

    def snapshot(self) -> dict[str, Any]:
        return {
            "technology": "3D-DRAM",
            "dies": len(self.dies),
            "tier_scales": list(self.tier_scales),
            "per_die": {
                f"die{i}": die.snapshot() for i, die in enumerate(self.dies)
            },
        }


def create_tiered_dram3d(
    name: str = "dram3d",
    *,
    dies: int = 4,
    tier_scales: tuple[float, ...] | None = None,
    channels_per_die: int = DRAM3D_SEGMENTS_PER_DIE,
    die_capacity_bytes: int = DRAM3D_DIE_CAPACITY_BYTES,
    memory_cycle_ps: int = TCK_PS,
    retain_history: bool = True,
    max_outstanding: int | None = None,
    interface_aggregation: bool = True,
) -> TieredDRAM3DMemory:
    """Build the default 4-die tiered 3D-DRAM backend with DMA wrapping.

    Vertical-channel organization (Step 2): each die sim carries
    ``channels_per_die`` segment controllers of 128 MiB (16 GiB per die);
    the 128 vertical-channel interfaces (64 GB/s each, shared across the 4
    die segments of a channel) are enforced by token-bucket limiters sitting
    between each die's DMA engine and its Ramulator wrapper.  Channel decode
    is ``(die_local_address // 2048) % 128``, matching the sim's
    CacheLineInterleave mapping exactly.  ``interface_aggregation=False``
    makes the limiters transparent (per-die-independent-IO approximation,
    retained as an A/B sensitivity arm).
    """
    from tvsim_core.memory.vertical_channel import (
        SharedChannelBus,
        VerticalChannelLimiter,
    )

    scales = tier_scales or tuple(1.0 for _ in range(dies))
    if len(scales) != dies:
        raise ValueError("tier_scales must match dies")
    # One bus state per vertical channel, shared by all dies' limiters.
    buses = [SharedChannelBus() for _ in range(channels_per_die)]
    backends: list[MemoryPort] = []
    for index, scale in enumerate(scales):
        ram = RamulatorMemory(
            f"{name}.die{index}",
            create_dram3d_die_simulation(scale, channels_per_die),
            memory_cycle_ps=memory_cycle_ps,
            # source_id indexes Ramulator2's per-source stats vectors, which
            # are sized for the external frontend's single source; nonzero
            # ids write out of bounds (heap corruption at teardown). Die
            # identity is carried by this wrapper, not by source_id.
            source_id=0,
            technology="3D-DRAM",
            retain_history=retain_history,
        )
        limiter = VerticalChannelLimiter(
            f"{name}.die{index}_vch",
            ram,
            buses,
            num_channels=channels_per_die,
            transaction_bytes=DRAM3D_TRANSACTION_BYTES,
            interface_aggregation=interface_aggregation,
        )
        backends.append(
            DMAEngine(
                f"{name}.die{index}_dma", limiter, DRAM3D_TRANSACTION_BYTES,
                max_outstanding=max_outstanding,
            )
        )
    return TieredDRAM3DMemory(
        name,
        backends,
        die_capacity_bytes=die_capacity_bytes,
        tier_scales=scales,
    )
