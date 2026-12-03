"""Per-core vertical-channel 3D-DRAM memory (PD-separated profile, stage P-C).

Design freeze (process/p16_pd_design_freeze.md, vertical-channel realignment
2026-10-20 = gate G10, dram3d_stack_pd.json memory.dram3d.vertical_bundles):
each core owns 8 VERTICAL channels; a channel is a slice across all 4 DRAM
dies (4 segments x 128 MiB = 512 MiB) with ONE shared 64 GB/s, 1024-pin
interface (TASA/ATLAS rank-sharing semantics — dies multiply capacity, never
bandwidth; this RETIRES the pre-2026-10-20 per-die-independent-IO assumption
of 2 independent 64 GB/s channels per die).  Per core: 8 x 512 MiB = 4 GiB
and 8 x 64 GB/s = 512 GB/s.

Modeling: one Ramulator2 simulation per (core, die) = 16 x 4 = 64 sims of 8
segment controllers each (128 MiB per segment, same injected Tasa timing
family as the homogeneous tiered backend — dram3d.py presets and
source_id=0 injection untouched, so the P2' per-die thermal tier mechanism
is unchanged).  The shared 64 GB/s interface per vertical channel is
enforced by a token-bucket ``VerticalChannelLimiter`` between each die's
DMA engine and its Ramulator wrapper; the 4 limiters of one core share the
core's 8 ``SharedChannelBus`` states.

Address contract: a flat 4 GiB bundle-local space per core; ``core`` selects
the bundle.  A core-local offset is decoded by ``vertical_channel_route``:
the 2048 B transaction granularity interleaves across the 8 channels
(``ch = (offset // 2048) % 8``), each channel's bytes grow contiguously
across its 4 die segments (``die = loc // 128 MiB``), and the sim-local
address is recomposed so the sim's CacheLineInterleave recovers exactly the
same channel (identity: ``(sim_addr // 2048) % 8 == ch``; see
process/p35_vertical_channel_backend.md for the derivation).  A core's DRAM
traffic never leaves its own bundle, by construction of the dispatcher's PD
address maps (weights partitioned per core, KV blocks assigned per sequence
to bundles).

Merged mode (stage P31, ``merged=True``) is NOT SUPPORTED under the vertical
organization: the C++ RangeChannelMapper would have to be re-derived for the
16-core x 8-segment mapping.  ``create_bundle_dram3d(merged=True)`` raises
NotImplementedError; the stage-P31 classes below are retained (inert) until
the remap lands — follow-up noted in process/p35_vertical_channel_backend.md.
The P31 classes refer to the retired 512 MiB-slice organization.

The per-die aggregate facade (``dies`` / ``snapshot()["per_die"]``) keeps
the thermal-feedback and stream-runner accounting interfaces identical to
the tiered backend.
"""

from __future__ import annotations

from typing import Any

from tvsim_core.engine.event import EventPriority
from tvsim_core.memory.dma import DMAEngine
from tvsim_core.memory.dram3d import (
    DRAM3D_ORG_PRESET,
    DRAM3D_TRANSACTION_BYTES,
    DRAM3D_VCH_ORG_PRESET,
    TCK_PS,
    VERTICAL_BUNDLE_CAPACITY_BYTES,
    VERTICAL_CHANNEL_SEGMENT_BYTES,
    VERTICAL_CHANNELS_PER_CORE,
    _ensure_dram3d_presets,
    create_dram3d_die_simulation,
)
from tvsim_core.memory.interface import (
    MemoryPort,
    MemoryRequest,
    accepted_token,
    complete_request,
)
from tvsim_core.memory.ramulator import RamulatorMemory
from tvsim_core.memory.vertical_channel import SharedChannelBus, VerticalChannelLimiter

# RETIRED organization constant (512 MiB = 2 retired-org channels x 256 MiB
# per die slice); still referenced by the inert stage-P31 merged-mode classes
# below.  The live bundle capacity is VERTICAL_BUNDLE_CAPACITY_BYTES.
DRAM3D_BUNDLE_SLICE_BYTES = 512 * 1024**2


# ---------------------------------------------------------------------------
# Vertical-channel address routing (Step 2, gate G10)
# ---------------------------------------------------------------------------
# Core-local offset decomposition (T = DRAM3D_TRANSACTION_BYTES = 2048,
# C = VERTICAL_CHANNELS_PER_CORE = 8):
#   offset = s*(C*T) + ch*T + b,   s >= 0, 0 <= ch < C, 0 <= b < T
# The C*T block interleaves channels; within one channel, successive s values
# grow contiguously: loc = s*T + b spans the channel's 512 MiB, split into
# 4 die segments of 128 MiB (die = loc // SEG).  The sim-local address
#   sim_addr = (seg // T)*(C*T) + ch*T + (seg % T)
# re-interleaves the segment content so the sim's CacheLineInterleave recovers
# exactly channel ch:  (sim_addr // T) % C = ((seg//T)*C + ch) % C = ch.


def vertical_channel_route(
    offset: int,
    channels_per_core: int = VERTICAL_CHANNELS_PER_CORE,
    segment_bytes: int = VERTICAL_CHANNEL_SEGMENT_BYTES,
) -> tuple[int, int, int]:
    """Map a core-local bundle offset to (channel, die, sim-local address)."""
    txn = DRAM3D_TRANSACTION_BYTES
    nch = channels_per_core
    ch = (offset // txn) % nch
    loc = (offset // (txn * nch)) * txn + offset % txn
    die = loc // segment_bytes
    seg = loc % segment_bytes
    sim_addr = (seg // txn) * (txn * nch) + ch * txn + seg % txn
    return ch, die, sim_addr


def vertical_channel_unroute(
    channel: int,
    die: int,
    sim_addr: int,
    channels_per_core: int = VERTICAL_CHANNELS_PER_CORE,
    segment_bytes: int = VERTICAL_CHANNEL_SEGMENT_BYTES,
) -> int:
    """Inverse of ``vertical_channel_route`` (round-trip audit)."""
    txn = DRAM3D_TRANSACTION_BYTES
    nch = channels_per_core
    seg = (sim_addr // (txn * nch)) * txn + sim_addr % txn
    loc = die * segment_bytes + seg
    s, b = divmod(loc, txn)
    return s * (txn * nch) + channel * txn + b


# ---------------------------------------------------------------------------
# Merged mode (stage P31): 4 x 64-channel sims with a range channel mapper
# ---------------------------------------------------------------------------


class _SliceSimView:
    """Per-core channel-pair view of a merged die simulation (stage P31).

    Presents the ``RamulatorMemory`` simulation surface (``try_send``,
    ``transaction_bytes``, ``pending``, ``stats``) for one core's address
    segment of a shared 64-channel die sim.  ``pending`` tracks the slice's
    accepted-not-yet-delivered requests — the exact quantity the standalone
    binding exposes per sim — so ``RamulatorMemory.needs_tick`` keeps the
    128-sim semantics unchanged.
    """

    def __init__(self, die: "_MergedDieSimulation", core: int) -> None:
        self._die = die
        self._core = core
        self._outstanding = 0

    @property
    def transaction_bytes(self) -> int:
        return self._die.simulation.transaction_bytes

    @property
    def pending(self) -> int:
        return self._outstanding

    def try_send(
        self,
        request_id: str,
        address: int,
        is_write: bool,
        source_id: int,
        size_bytes: int,
    ) -> bool:
        accepted = self._die.simulation.try_send(
            request_id,
            address + self._core * self._die.segment_bytes,
            is_write,
            source_id,
            size_bytes,
        )
        if accepted:
            self._die.owner[request_id] = self._core
            self._outstanding += 1
        return accepted

    @property
    def stats(self) -> dict[str, Any]:
        """Die stats restricted to this view's channel pair.

        Keeps ``RamulatorMemory.collect_command_stats`` per-slice so the
        128-slice rollup matches the 128-sim mode exactly.
        """
        stats = self._die.simulation.stats
        mem = stats.get("memory_system", {})
        controllers = mem.get("controller", {})
        if not isinstance(controllers, list):
            controllers = [controllers]
        group = self._die.channels_per_group
        lo = self._core * group
        pair = controllers[lo : lo + group]
        reads = sum(c.get("num_read_reqs", 0) for c in pair if isinstance(c, dict))
        writes = sum(c.get("num_write_reqs", 0) for c in pair if isinstance(c, dict))
        return {
            "memory_system": {
                "controller": pair,
                "total_num_read_requests": reads,
                "total_num_write_requests": writes,
            }
        }


class _MergedDieSimulation:
    """One merged 64-channel die simulation plus its per-core views."""

    def __init__(
        self,
        simulation: Any,
        cores: int,
        segment_bytes: int,
        channels_per_group: int,
    ) -> None:
        self.simulation = simulation
        self.segment_bytes = segment_bytes
        self.channels_per_group = channels_per_group
        self.views = [_SliceSimView(self, core) for core in range(cores)]
        # request_id -> owning view (completion demux)
        self.owner: dict[str, int] = {}

    def take_completions_by_view(self) -> list[tuple[int, list]]:
        grouped: dict[int, list] = {}
        order: list[int] = []
        for raw in self.simulation.take_completions():
            core = self.owner.pop(raw["request_id"])
            if core not in grouped:
                grouped[core] = []
                order.append(core)
            self.views[core]._outstanding -= 1
            grouped[core].append(raw)
        return [(core, grouped[core]) for core in order]


class _MergedPairProxy:
    """Coordinator tick unit for one core's channel pair in a merged die sim.

    The P-E coordinator arms/tracks these exactly like the 128 slice rams:
    same first-tick anchoring, same busy-drop condition.  A proxy's tick is
    realized as one bit of the die sim's group mask.
    """

    __slots__ = ("die_ram", "die", "pair")

    def __init__(self, die_ram: "_MergedDieRam", die: int, pair: int) -> None:
        self.die_ram = die_ram
        self.die = die
        self.pair = pair


class _MergedDieRam:
    """Die-level driver for a merged 64-channel simulation (stage P31)."""

    def __init__(
        self,
        name: str,
        merged: _MergedDieSimulation,
        slice_rams: list[RamulatorMemory],
    ) -> None:
        self.name = name
        self._merged = merged
        self._slice_rams = slice_rams

    def slice_ram(self, core: int) -> RamulatorMemory:
        return self._slice_rams[core]

    def pair_busy(self, pair: int) -> bool:
        """The 128-sim coordinator's needs_tick condition for this pair."""
        return self._slice_rams[pair].needs_tick

    def tick_masked(self, mask: int, kernel: Any) -> None:
        self._merged.simulation.tick_masked(1, mask)
        for pair, raws in self._merged.take_completions_by_view():
            self._slice_rams[pair].deliver_completions(raws, kernel)


def _create_merged_die_simulation(
    tier_scale: float,
    cores: int,
    channels_per_group: int,
):
    """One merged die sim: cores x channels_per_group channels, range-mapped.

    Core c's 512 MiB segment is pinned to channels
    [c*channels_per_group, (c+1)*channels_per_group) by the C++
    RangeChannelMapper; per-group masked ticking reproduces the standalone
    slice sims' tick schedules.
    """
    import ramulator

    tier_name = _ensure_dram3d_presets(tier_scale)
    frontend = ramulator.frontend.External(clock_ratio=1)
    dram = ramulator.dram.LPDDR5(
        org_preset=DRAM3D_ORG_PRESET,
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
        for _ in range(cores * channels_per_group)
    ]
    memory = ramulator.memory_system.GenericDRAMGroupMasked(
        clock_ratio=1,
        controllers=controllers,
        channel_mapper=ramulator.channel_mapper.RangeChannelMapper(
            block_bits=DRAM3D_BUNDLE_SLICE_BYTES.bit_length() - 1,
            channels_per_block=channels_per_group,
        ),
        channels_per_group=channels_per_group,
    )
    return ramulator.Simulation(frontend, memory)


class _DieAggregate:
    """Read-only per-die rollup of the 32 bundle slices (stats facade)."""

    def __init__(self, owner: "BundleDRAM3DMemory", die: int) -> None:
        self._owner = owner
        self._die = die

    @property
    def read_bytes(self) -> int:
        return sum(
            self._owner._slice(core, self._die).read_bytes
            for core in range(self._owner.cores)
        )

    @property
    def write_bytes(self) -> int:
        return sum(
            self._owner._slice(core, self._die).write_bytes
            for core in range(self._owner.cores)
        )


class BundleDRAM3DMemory:
    """16-core x 4-die vertical-channel bundle memory, tiered-backend API.

    Tick coordination (stage P-E): the 64 die sims do NOT self-schedule
    their per-tick kernel events; this wrapper drives them from a single
    "bundle_tick" event per memory cycle, ticking exactly the sims that
    have work (``needs_tick``).  Per-sim tick sequences are unchanged —
    every busy sim still advances one memory cycle per global cycle —
    so completion times are preserved (equivalence evidence:
    model_validation/evidence/pd_bundle_perf_equivalence.json).
    """

    def __init__(
        self,
        name: str,
        backends: list[list[MemoryPort]],
        rams: list[list["RamulatorMemory"]],
        *,
        tier_scales: tuple[float, ...],
        stripe_bytes: int = DRAM3D_TRANSACTION_BYTES,
        cycle_ps: int = TCK_PS,
        merged_die_rams: list["_MergedDieRam"] | None = None,
        channels_per_core: int = VERTICAL_CHANNELS_PER_CORE,
        bundle_capacity_bytes: int = VERTICAL_BUNDLE_CAPACITY_BYTES,
    ) -> None:
        # backends[core][die] (DMA- and limiter-wrapped); rams[core][die]
        # are the RamulatorMemory wrappers the coordinator ticks.
        if not backends or not backends[0]:
            raise ValueError("backends must be a non-empty core x die matrix")
        if len(backends[0]) != 4:
            raise ValueError("the vertical-channel organization is 4 dies")
        if stripe_bytes != DRAM3D_TRANSACTION_BYTES:
            # The routing math interleaves channels at exactly the
            # transaction granularity; any other stripe silently corrupts
            # the (channel, die) placement.
            raise ValueError("stripe_bytes must equal the 2048 B transaction")
        if merged_die_rams is not None and len(merged_die_rams) != len(backends[0]):
            raise ValueError("merged_die_rams must match the die count")
        self.name = name
        self.cores = len(backends)
        self.dies_per_core = len(backends[0])
        self._backends = backends
        self._rams = rams
        self.tier_scales = tier_scales
        if channels_per_core <= 0:
            raise ValueError("channels_per_core must be positive")
        if bundle_capacity_bytes % (self.dies_per_core * channels_per_core * stripe_bytes):
            raise ValueError(
                "bundle capacity must split into transaction-aligned per-channel segments"
            )
        self.channels_per_core = channels_per_core
        self.channel_segment_bytes = (
            bundle_capacity_bytes // (self.dies_per_core * channels_per_core)
        )
        self.bundle_capacity_bytes = bundle_capacity_bytes
        self.stripe_bytes = stripe_bytes
        self.cycle_ps = cycle_ps
        self._pending: dict[str, tuple[MemoryRequest, int]] = {}
        self._tick_scheduled = False
        # Per-slice next tick time + reverse time->slices map (tick
        # coordination, stage P-E).
        self._next_due: dict[Any, int] = {}
        self._due_map: dict[int, dict[Any, None]] = {}
        # Stage P31 merged mode: per-die merged sims ticked by group mask;
        # the coordinator arms one _MergedPairProxy per (core, die) in place
        # of the 128 slice rams.
        self._merged_die_rams = merged_die_rams
        self._proxies: list[list[_MergedPairProxy]] | None = None
        if merged_die_rams is not None:
            self._proxies = [
                [_MergedPairProxy(merged_die_rams[die], die, core) for die in range(self.dies_per_core)]
                for core in range(self.cores)
            ]
        self.dies = [_DieAggregate(self, d) for d in range(self.dies_per_core)]

    def _slice(self, core: int, die: int) -> MemoryPort:
        return self._backends[core][die]

    def _arm_unit(self, core: int, die: int, now_ps: int) -> None:
        if self._proxies is None:
            self._arm_slice(self._rams[core][die], now_ps)
        else:
            self._arm_slice(self._proxies[core][die], now_ps)

    @property
    def busy_ps(self) -> int:
        return sum(
            getattr(backend, "busy_ps", 0)
            for row in self._backends
            for backend in row
        )

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        core, offset = divmod(request.address, self.bundle_capacity_bytes)
        if core >= self.cores:
            raise ValueError(
                f"address {request.address} beyond {self.cores}-core bundle space"
            )
        # Split at transaction boundaries so a request of any size is served
        # at 2048 B granularity; each piece is routed by
        # ``vertical_channel_route`` (channel interleave first, then the
        # channel's contiguous 4-segment span).
        pieces: list[MemoryRequest] = []
        remaining = request.size_bytes
        cursor = offset
        while remaining > 0:
            stripe_off = cursor % self.stripe_bytes
            chunk = min(remaining, self.stripe_bytes - stripe_off)
            pieces.append((cursor, chunk))
            cursor += chunk
            remaining -= chunk
        if len(pieces) == 1:
            sub = self._slice_request(request, pieces[0][0], pieces[0][1])
            port = self._slice_port(core, pieces[0][0])
            result = port.try_accept(sub, now_ps, kernel)
            self._arm_unit(core, self._die_of(pieces[0][0]), now_ps)
            self._ensure_tick(kernel)
            return result
        # multi-slice: track and complete the original after all pieces
        self._pending[request.request_id] = (request, len(pieces))
        for index, (off, chunk) in enumerate(pieces):
            sub = self._slice_request(request, off, chunk, suffix=f".bs{index}")
            self._slice_port(core, off).try_accept(sub, now_ps, kernel)
            self._arm_unit(core, self._die_of(off), now_ps)
        self._ensure_tick(kernel)
        return accepted_token(request, self.name)

    def _die_of(self, offset: int) -> int:
        return vertical_channel_route(
            offset, self.channels_per_core, self.channel_segment_bytes
        )[1]

    def _slice_port(self, core: int, offset: int) -> MemoryPort:
        die = self._die_of(offset)
        return self._backends[core][die]

    def _slice_request(
        self, request: MemoryRequest, offset: int, size: int, suffix: str = ""
    ) -> MemoryRequest:
        local = vertical_channel_route(
            offset, self.channels_per_core, self.channel_segment_bytes
        )[2]
        return MemoryRequest(
            request_id=f"{request.request_id}{suffix}",
            address=local,
            size_bytes=size,
            is_write=request.is_write,
            completion_token=(
                f"{request.token(self.name)}{suffix}" if suffix
                else request.completion_token
            ),
            completion_target=self.name if suffix else request.completion_target,
            completion_kind=(
                "bundle_slice_complete" if suffix else request.completion_kind
            ),
            completion_payload=(
                request.request_id if suffix else request.completion_payload
            ),
            produce_completion_token=(
                False if suffix else request.produce_completion_token
            ),
            memory_space=request.memory_space,
        )

    def on_event(self, event: Any, kernel: Any) -> None:
        kind = getattr(event, "kind", None)
        if kind == "bundle_tick":
            self._tick_scheduled = False
            self._on_tick(kernel)
            return
        if kind != "bundle_slice_complete":
            raise ValueError(f"{self.name}: unknown event {event.kind}")
        request_id = event.payload.request.completion_payload
        request, remaining = self._pending[request_id]
        remaining -= 1
        if remaining:
            self._pending[request_id] = (request, remaining)
        else:
            self._pending.pop(request_id)
            complete_request(kernel, self.name, request)

    # ------------------------------------------------------------------
    # Tick coordination (stage P-E)
    # ------------------------------------------------------------------
    # Per-slice tick times are EXACTLY the self-scheduled ones: a slice
    # (re-)activating at time T ticks first at T + cycle and then every
    # cycle while it has work.  The coordinator merely merges the 128
    # per-slice kernel events into one event per distinct tick timestamp
    # (slices activated by the same fan-out burst share a grid, so this
    # collapses to one event per cycle in production runs).

    def _arm_slice(self, ram: "RamulatorMemory", now_ps: int) -> None:
        """Anchor a slice's tick grid at first activation (idle -> busy),
        matching the old self-scheduled first tick at accept + cycle."""
        if ram in self._next_due:
            return
        due = now_ps + self.cycle_ps
        self._next_due[ram] = due
        self._due_map.setdefault(due, {})[ram] = None

    def _ensure_tick(self, kernel: Any) -> None:
        if self._tick_scheduled:
            return
        if not self._due_map:
            return
        kernel.schedule(
            min(self._due_map),
            self.name,
            "bundle_tick",
            priority=EventPriority.COMPLETION,
        )
        self._tick_scheduled = True

    def _on_tick(self, kernel: Any) -> None:
        now = kernel.now_ps
        rams = self._due_map.pop(now, None)
        if rams is None:
            # Stale coordinator event (an earlier arm moved the grid);
            # nothing is due at this time.
            return
        nxt = now + self.cycle_ps
        if self._proxies is not None:
            self._on_tick_merged(now, rams, nxt, kernel)
            return
        nxt_set = None
        for ram in rams:
            if not ram.needs_tick:
                del self._next_due[ram]
                continue
            busy = ram.tick_once(kernel)
            if busy:
                self._next_due[ram] = nxt
                if nxt_set is None:
                    nxt_set = self._due_map.get(nxt)
                    if nxt_set is None:
                        nxt_set = self._due_map[nxt] = {}
                nxt_set[ram] = None
            else:
                del self._next_due[ram]
        self._ensure_tick(kernel)

    def _on_tick_merged(
        self, now: int, proxies: dict, nxt: int, kernel: Any
    ) -> None:
        """Merged-mode tick (stage P31).

        Each due proxy stands for one core's channel pair and follows the
        exact 128-sim per-slice schedule (busy check, drop-when-idle,
        re-arm at the next cycle only when still busy after the tick).
        Busy pairs set one bit of their die sim's group mask; each die sim
        is then advanced once, ticking only the masked groups — so a
        pair's controllers see precisely the tick sequence the standalone
        slice sim would have produced.
        """
        masks = [0] * self.dies_per_core
        due_pairs: list[_MergedPairProxy] = []
        for proxy in proxies:
            if not proxy.die_ram.pair_busy(proxy.pair):
                del self._next_due[proxy]
                continue
            masks[proxy.die] |= 1 << proxy.pair
            due_pairs.append(proxy)
        assert self._merged_die_rams is not None
        for die, mask in enumerate(masks):
            if mask:
                self._merged_die_rams[die].tick_masked(mask, kernel)
        nxt_set = None
        for proxy in due_pairs:
            if proxy.die_ram.pair_busy(proxy.pair):
                self._next_due[proxy] = nxt
                if nxt_set is None:
                    nxt_set = self._due_map.get(nxt)
                    if nxt_set is None:
                        nxt_set = self._due_map[nxt] = {}
                nxt_set[proxy] = None
            else:
                del self._next_due[proxy]
        self._ensure_tick(kernel)

    def register_backends(self, kernel: Any) -> None:
        for row in self._backends:
            for backend in row:
                kernel.register(backend)
                if hasattr(backend, "register_backends"):
                    backend.register_backends(kernel)

    def collect_command_stats(self) -> None:
        for row in self._backends:
            for backend in row:
                collect = getattr(backend, "collect_command_stats", None)
                if callable(collect):
                    collect()

    def snapshot(self) -> dict[str, Any]:
        per_die: dict[str, Any] = {}
        for die in range(self.dies_per_core):
            slices = [self._slice(core, die) for core in range(self.cores)]
            per_die[f"die{die}"] = {
                "technology": "3D-DRAM",
                "bundle_slices": self.cores,
                "read_bytes": sum(s.read_bytes for s in slices),
                "write_bytes": sum(s.write_bytes for s in slices),
            }
        return {
            "technology": "3D-DRAM",
            "organization": "per_core_vertical_channels",
            "cores": self.cores,
            "dies": self.dies_per_core,
            "tier_scales": list(self.tier_scales),
            "per_die": per_die,
        }


def create_bundle_dram3d(
    name: str = "dram3d_bundles",
    *,
    cores: int,
    dies: int = 4,
    stripe_bytes: int = DRAM3D_TRANSACTION_BYTES,
    tier_scales: tuple[float, ...] | None = None,
    retain_history: bool = True,
    max_outstanding: int | None = None,
    merged: bool = False,
    interface_aggregation: bool = True,
    channels_per_core: int = VERTICAL_CHANNELS_PER_CORE,
    bundle_capacity_bytes: int = VERTICAL_BUNDLE_CAPACITY_BYTES,
) -> BundleDRAM3DMemory:
    """Build the per-core vertical-channel 3D-DRAM backend (PD profiles).

    Each (core, die) sim carries 8 segment controllers of 128 MiB (1 GiB
    per die sim, 4 GiB per core); the 4 limiters of one core share the
    core's 8 vertical-channel bus states (64 GB/s each).  Sim count is
    cores x 4, unchanged from the retired slice organization.

    ``interface_aggregation=False`` makes the limiters transparent — the
    approximate per-die-independent-IO behaviour, retained as an A/B
    sensitivity arm.

    ``merged=True`` is not supported under the vertical organization
    (the RangeChannelMapper would need a 16-core x 8-segment remap;
    follow-up recorded in process/p35_vertical_channel_backend.md).
    """
    if merged:
        raise NotImplementedError(
            "merged bundle mode is not supported under the vertical-channel "
            "organization: RangeChannelMapper must be re-derived for the "
            "16-core x 8-segment mapping (Step-2 follow-up)"
        )
    if dies != 4:
        raise ValueError("the vertical-channel organization is 4 dies")
    scales = tier_scales or tuple(1.0 for _ in range(dies))
    if len(scales) != dies:
        raise ValueError("tier_scales must match dies")
    if channels_per_core <= 0 or channels_per_core & (channels_per_core - 1):
        raise ValueError("channels_per_core must be a power of two")
    backends: list[list[MemoryPort]] = []
    rams: list[list[RamulatorMemory]] = []
    limiters: list[list[VerticalChannelLimiter]] = []
    for core in range(cores):
        # One bus state per vertical channel of this core, shared by the
        # limiters of the core's 4 die sims (TASA rank-sharing semantics:
        # the 4 segments of a channel share one 64 GB/s interface).
        buses = [SharedChannelBus() for _ in range(channels_per_core)]
        row: list[MemoryPort] = []
        rams_row: list[RamulatorMemory] = []
        limiters_row: list[VerticalChannelLimiter] = []
        for die in range(dies):
            ram = RamulatorMemory(
                f"{name}.core{core}.die{die}",
                create_dram3d_die_simulation(
                    scales[die],
                    channels_per_core,
                    org_preset=DRAM3D_VCH_ORG_PRESET,
                ),
                memory_cycle_ps=TCK_PS,  # injected Tasa preset tick (2 ns)
                # source_id indexes Ramulator2's per-source stats vectors,
                # sized for the external frontend's single source; nonzero
                # ids corrupt the heap at teardown (same constraint as
                # dram3d.py).
                source_id=0,
                technology="3D-DRAM",
                retain_history=retain_history,
                # Stage P-E: the bundle coordinator drives ticks.
                external_tick=True,
            )
            rams_row.append(ram)
            limiter = VerticalChannelLimiter(
                f"{name}.core{core}.die{die}_vch",
                ram,
                buses,
                num_channels=channels_per_core,
                transaction_bytes=DRAM3D_TRANSACTION_BYTES,
                interface_aggregation=interface_aggregation,
            )
            limiters_row.append(limiter)
            row.append(
                DMAEngine(
                    f"{name}.core{core}.die{die}_dma",
                    limiter,
                    DRAM3D_TRANSACTION_BYTES,
                    max_outstanding=max_outstanding,
                )
            )
        backends.append(row)
        rams.append(rams_row)
        limiters.append(limiters_row)
    bundle = BundleDRAM3DMemory(
        name, backends, rams, tier_scales=scales,
        stripe_bytes=stripe_bytes,
        channels_per_core=channels_per_core,
        bundle_capacity_bytes=bundle_capacity_bytes,
    )
    # Late (post-retry) DMA dispatches can land in an idle, already-dropped
    # die sim; re-arm its tick slot on every forward so the coordinator
    # never loses it.  Arming must also schedule the coordinator event —
    # ``_arm_unit`` alone only updates the bookkeeping maps.
    for core in range(cores):
        for die in range(dies):
            limiters[core][die]._on_forward = (
                lambda now_ps, kernel, c=core, d=die: (
                    bundle._arm_unit(c, d, now_ps),
                    bundle._ensure_tick(kernel),
                )
            )
    return bundle


def _create_merged_bundle_dram3d(
    name: str,
    *,
    cores: int,
    dies: int,
    channels_per_bundle_slice: int,
    stripe_bytes: int,
    scales: tuple[float, ...],
    retain_history: bool,
    max_outstanding: int | None,
) -> BundleDRAM3DMemory:
    """Merged-mode construction (stage P31): one 64-channel sim per die."""
    die_rams: list[_MergedDieRam] = []
    for die in range(dies):
        merged_sim = _MergedDieSimulation(
            _create_merged_die_simulation(
                scales[die], cores, channels_per_bundle_slice
            ),
            cores,
            segment_bytes=DRAM3D_BUNDLE_SLICE_BYTES,
            channels_per_group=channels_per_bundle_slice,
        )
        slice_rams = [
            RamulatorMemory(
                f"{name}.core{core}.die{die}",
                merged_sim.views[core],
                memory_cycle_ps=TCK_PS,  # injected Tasa preset tick (2 ns)
                # source_id indexes Ramulator2's per-source stats vectors,
                # sized for the external frontend's single source; nonzero
                # ids corrupt the heap at teardown (same constraint as
                # dram3d.py).
                source_id=0,
                technology="3D-DRAM",
                retain_history=retain_history,
                # The merged coordinator drives ticks via group masks.
                external_tick=True,
            )
            for core in range(cores)
        ]
        die_rams.append(
            _MergedDieRam(f"{name}.die{die}.merged", merged_sim, slice_rams)
        )
    backends: list[list[MemoryPort]] = []
    rams: list[list[RamulatorMemory]] = []
    for core in range(cores):
        row: list[MemoryPort] = []
        rams_row: list[RamulatorMemory] = []
        for die in range(dies):
            ram = die_rams[die].slice_ram(core)
            rams_row.append(ram)
            row.append(
                DMAEngine(
                    f"{name}.core{core}.die{die}_dma",
                    ram,
                    DRAM3D_TRANSACTION_BYTES,
                    max_outstanding=max_outstanding,
                )
            )
        backends.append(row)
        rams.append(rams_row)
    return BundleDRAM3DMemory(
        name,
        backends,
        rams,
        tier_scales=scales,
        stripe_bytes=stripe_bytes,
        merged_die_rams=die_rams,
    )
