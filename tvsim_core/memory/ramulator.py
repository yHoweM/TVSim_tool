"""Event-kernel adapter for an externally driven Ramulator2 simulation."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Keep the vendored bindings usable without an editable install.  The extension
# links against libramulator.so by its bare soname, so preload that library by
# absolute path after relocating the repository.
_RAMULATOR_ROOT = (
    Path(__file__).resolve().parents[2] / "third_party" / "ramulator" / "ramulator2"
)
_RAMULATOR_PYTHON = _RAMULATOR_ROOT / "python"
_RAMULATOR_LIBRARY = _RAMULATOR_ROOT / "libramulator.so"
if _RAMULATOR_PYTHON.is_dir() and str(_RAMULATOR_PYTHON) not in sys.path:
    sys.path.insert(0, str(_RAMULATOR_PYTHON))
if _RAMULATOR_LIBRARY.is_file():
    ctypes.CDLL(str(_RAMULATOR_LIBRARY), mode=ctypes.RTLD_GLOBAL)

from tvsim_core.memory.interface import MemoryRequest, accepted_token, complete_request
from tvsim_core.engine.event import EventPriority, Retry


# Ramulator2's LPDDR5 module ships org presets only for x16 (dq=16). We inject
# x32/x64 presets so the same timing model drives a wider data bus. Column count
# stays 1024 (not scaled with width) to keep rows compact and bank parallelism
# high; a wider column count starves bank-level parallelism and halves utilization.
_LPDDR5_EXTRA_ORG_PRESETS = {
    "LPDDR5_16Gb_x32": {
        "density": 16384, "dq": 32, "channel_width": 32, "rank": 1,
        "bankgroup": 4, "bank": 4, "row": 65536, "column": 1024,
    },
    "LPDDR5_64Gb_x32": {
        "density": 65536, "dq": 32, "channel_width": 32, "rank": 1,
        "bankgroup": 4, "bank": 4, "row": 65536, "column": 1024,
    },
    "LPDDR5_128Gb_x64": {
        "density": 131072, "dq": 64, "channel_width": 64, "rank": 1,
        "bankgroup": 8, "bank": 4, "row": 65536, "column": 1024,
    },
}


def _ensure_lpddr5_org_presets() -> None:
    """Inject x32/x64 org presets into Ramulator's LPDDR5 class (idempotent)."""
    import ramulator
    existing = dict(ramulator.dram.LPDDR5.org_presets)
    for name, spec in _LPDDR5_EXTRA_ORG_PRESETS.items():
        if name not in existing:
            existing[name] = spec
    ramulator.dram.LPDDR5.org_presets = existing


# Map a desired channel width (bits) to an org preset name.
_LPDDR5_ORG_BY_WIDTH = {
    16: "LPDDR5_16Gb_x16",
    32: "LPDDR5_16Gb_x32",
    64: "LPDDR5_128Gb_x64",
}


def create_public_lpddr5_simulation(channel_width_bits: int = 16):
    """Construct the clean-room LPDDR5-6400 Ramulator profile.

    ``channel_width_bits`` selects the data-bus width (16/32/64). Peak bandwidth
    scales linearly: x16=12.8 GB/s, x32=25.6 GB/s, x64=51.2 GB/s. Wider
    channels require org presets not shipped by Ramulator2; this function injects
    them into ``LPDDR5.org_presets`` on first call.
    """
    import ramulator

    if channel_width_bits not in _LPDDR5_ORG_BY_WIDTH:
        raise ValueError(f"unsupported channel_width_bits {channel_width_bits}; pick 16/32/64")
    _ensure_lpddr5_org_presets()
    org_preset = _LPDDR5_ORG_BY_WIDTH[channel_width_bits]

    frontend = ramulator.frontend.External(clock_ratio=1)
    dram = ramulator.dram.LPDDR5(
        org_preset=org_preset,
        timing_preset="LPDDR5_6400",
        rank=1,
    )
    controller = ramulator.controller.LPDDR5(
        dram=dram,
        scheduler=ramulator.scheduler.FRFCFS(),
        refresh_manager=ramulator.refresh_manager.AllBank(),
        row_policy=ramulator.row_policy.Open(),
        addr_mapper=ramulator.addr_mapper.RoBaRaCoCh(),
    )
    memory = ramulator.memory_system.GenericDRAM(
        clock_ratio=1,
        controllers=[controller],
        channel_mapper=ramulator.channel_mapper.CacheLineInterleave(),
    )
    return ramulator.Simulation(frontend, memory)


@dataclass(frozen=True)
class RamulatorCompletion:
    request_id: str
    arrive: int
    depart: int
    type_id: int
    source_id: int
    size_bytes: int


class RamulatorMemory:
    """Bridge Ramulator callbacks into TVSim completion events.

    ``simulation`` must expose ``try_send``, ``tick``, ``take_completions`` and
    ``pending``. The production implementation is the extended Ramulator2
    nanobind wrapper; tests may inject a deterministic fake.
    """

    def __init__(
        self,
        name: str,
        simulation: Any,
        *,
        memory_cycle_ps: int,
        source_id: int = 0,
        technology: str = "LPDDR5",
        proxy: bool = False,
        retain_history: bool = True,
        external_tick: bool = False,
    ) -> None:
        if memory_cycle_ps <= 0:
            raise ValueError("memory_cycle_ps must be positive")
        if technology == "HBF" and proxy:
            raise ValueError("proxy technology must be named HB-WMEM/HBM3-proxy, not HBF")
        self.name = name
        self.simulation = simulation
        self.memory_cycle_ps = memory_cycle_ps
        self.source_id = source_id
        self.technology = technology
        self.proxy = proxy
        # When True, an outer coordinator (BundleDRAM3DMemory, stage P-E)
        # drives ticks via tick_once(); this wrapper never self-schedules.
        self._external_tick = external_tick
        # Completion log retention; long production runs (full-model LLM
        # decode: O(10^8) transactions) must disable it to bound memory.
        self.retain_history = retain_history
        self._requests: dict[str, MemoryRequest] = {}
        self._credit_waiters: list[str] = []
        self._credit_sequence = 0
        self._tick_scheduled = False
        self.command_stats: dict[str, int] = {}
        self.command_metrics: dict[str, float] = {}
        self.completed: list[RamulatorCompletion] = []
        self._busy_ps = 0
        # Cumulative served bytes (physical transaction granularity); used
        # for per-interval per-die traffic deltas on long production runs.
        self.read_bytes = 0
        self.write_bytes = 0

    @property
    def busy_ps(self) -> int:
        return self._busy_ps

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        if request.request_id in self._requests:
            raise ValueError(f"duplicate request id: {request.request_id}")
        transaction_bytes = getattr(self.simulation, "transaction_bytes", None)
        if transaction_bytes is not None and request.size_bytes != transaction_bytes:
            raise ValueError(
                f"Ramulator requires {transaction_bytes}-byte transactions; "
                "fragment larger transfers in DMA"
            )
        accepted = self.simulation.try_send(
            request.request_id,
            request.address,
            request.is_write,
            self.source_id,
            request.size_bytes,
        )
        if not accepted:
            token = f"{self.name}.queue_credit.{self._credit_sequence}"
            self._credit_sequence += 1
            kernel.token(token)
            self._credit_waiters.append(token)
            self._ensure_tick(now_ps, kernel)
            return Retry("ramulator_request_queue_full", token, self.name)
        self._requests[request.request_id] = request
        self._ensure_tick(now_ps, kernel)
        return accepted_token(request, self.name)

    @property
    def needs_tick(self) -> bool:
        """Whether the simulation has work left (pending requests or credit
        waiters).  Read by the bundle tick coordinator (stage P-E)."""
        return bool(self.simulation.pending) or bool(self._credit_waiters)

    def _ensure_tick(self, now_ps: int, kernel: Any) -> None:
        if self._external_tick:
            # The bundle coordinator drives ticks; no self-scheduling.
            return
        if not self._tick_scheduled:
            kernel.schedule(
                now_ps + self.memory_cycle_ps,
                self.name,
                "ramulator_tick",
                priority=EventPriority.COMPLETION,
            )
            self._tick_scheduled = True

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind != "ramulator_tick":
            raise ValueError(f"unknown Ramulator event {event.kind}")
        self._tick_scheduled = False
        self.tick_once(kernel)
        if self.needs_tick:
            self._ensure_tick(kernel.now_ps, kernel)

    def tick_once(self, kernel: Any) -> bool:
        """Advance the simulation one memory cycle and deliver completions.

        Shared by the self-scheduled path (on_event) and the bundle tick
        coordinator (stage P-E); the per-sim tick sequence is identical
        either way.  Returns ``self.needs_tick`` so coordinators avoid a
        second property read per tick.
        """
        self.simulation.tick(1)
        self.deliver_completions(self.simulation.take_completions(), kernel)
        return self.needs_tick

    def deliver_completions(self, completions: list, kernel: Any) -> None:
        """Deliver one tick's raw completions as kernel events.

        Also called by the merged bundle die coordinator (stage P31), which
        ticks a shared multi-group simulation and routes each completion to
        the per-slice wrapper that owns the request.
        """
        if not completions:
            # Fast path: no completion machinery at all on empty ticks
            # (the bundle coordinator ticks 128 sims per cycle; stage P-E).
            return
        self._wake_credit_waiters(kernel)
        # Consecutive internal sub-request completions (completion_target set,
        # no public token, caller payload) are delivered as one batched event
        # per (target, kind) run instead of one event per transaction.  This
        # preserves ordering, timing and payloads while cutting O(transactions)
        # heap events from production-scale streams; the only such consumer is
        # the DMA burst engine, which handles "<kind>_batch".
        batch_target: str | None = None
        batch_kind: str | None = None
        batch_payloads: list[Any] = []

        def flush_batch() -> None:
            nonlocal batch_target, batch_kind, batch_payloads
            if batch_target is None:
                return
            kernel.schedule(
                kernel.now_ps,
                batch_target,
                batch_kind,
                batch_payloads,
                priority=EventPriority.COMPLETION,
            )
            batch_target = None
            batch_kind = None
            batch_payloads = []

        for raw in completions:
            completion = RamulatorCompletion(**raw)
            request = self._requests.pop(completion.request_id)
            if self.retain_history:
                self.completed.append(completion)
            duration_ps = (completion.depart - completion.arrive) * self.memory_cycle_ps
            if duration_ps > 0:
                self._busy_ps += duration_ps
            if request.is_write:
                self.write_bytes += request.size_bytes
            else:
                self.read_bytes += request.size_bytes
            payload = request.completion_payload if request.completion_payload is not None else completion
            if (
                request.completion_target is not None
                and not request.produce_completion_token
                and request.completion_payload is not None
            ):
                kind = f"{request.completion_kind}_batch"
                if batch_target is not None and (
                    batch_target != request.completion_target or batch_kind != kind
                ):
                    flush_batch()
                batch_target = request.completion_target
                batch_kind = kind
                batch_payloads.append(payload)
                continue
            flush_batch()
            complete_request(kernel, self.name, request, payload)
        flush_batch()

    def _wake_credit_waiters(self, kernel: Any) -> None:
        waiters, self._credit_waiters = self._credit_waiters, []
        for token in waiters:
            if not kernel.token(token).ready:
                kernel.produce_ephemeral_token(token)

    _COUNT_KEYS = (
        "num_read_reqs",
        "num_write_reqs",
        "num_maintenance_reqs",
        "num_maintenance_reqs_served",
        "num_read_reqs_served",
        "num_write_reqs_served",
        "row_hits",
        "row_misses",
        "row_conflicts",
        "read_row_hits",
        "read_row_misses",
        "read_row_conflicts",
        "write_row_hits",
        "write_row_misses",
        "write_row_conflicts",
        "cas_issued",
        "cas_skipped",
        "act2_deadline_forced",
        "act2_deferred",
        "cycles",
    )
    _METRIC_KEYS = (
        "read_latency",
        "avg_read_latency",
        "read_throughput_MBps",
        "write_throughput_MBps",
        "total_throughput_MBps",
        "queue_len_avg",
        "read_queue_len_avg",
        "write_queue_len_avg",
    )

    def collect_command_stats(self) -> dict[str, int]:
        """Snapshot traceable DRAM command-level stats from the simulation.

        Populates ``command_stats`` (integer request/row/CAS counts) and
        ``command_metrics`` (latency/throughput/queue averages) by walking the
        Ramulator2 ``stats`` dict. Aggregates across controllers when the
        memory system reports more than one. Silently returns the existing
        snapshot when the simulation exposes no ``stats`` attribute, so the
        deterministic fakes used in unit tests keep working.
        """

        stats = getattr(self.simulation, "stats", None)
        if not isinstance(stats, dict):
            return dict(self.command_stats)
        mem_system = stats.get("memory_system", {})
        if not isinstance(mem_system, dict):
            return dict(self.command_stats)
        controller = mem_system.get("controller", {})
        controllers = controller if isinstance(controller, list) else [controller]
        counts: dict[str, float] = {}
        metrics: dict[str, float] = {}
        for ctrl in controllers:
            if not isinstance(ctrl, dict):
                continue
            for key in self._COUNT_KEYS:
                value = ctrl.get(key, 0)
                if isinstance(value, (int, float)):
                    counts[key] = counts.get(key, 0.0) + float(value)
            for key in self._METRIC_KEYS:
                value = ctrl.get(key, 0)
                if isinstance(value, (int, float)):
                    metrics[key] = metrics.get(key, 0.0) + float(value)
        for key in ("total_num_read_requests", "total_num_write_requests"):
            value = mem_system.get(key, 0)
            if isinstance(value, (int, float)):
                counts[key] = float(value)
        self.command_stats = {k: int(v) for k, v in sorted(counts.items())}
        self.command_metrics = {k: float(v) for k, v in sorted(metrics.items())}
        return dict(self.command_stats)

    def snapshot(self) -> dict[str, Any]:
        return {
            "technology": self.technology,
            "proxy": self.proxy,
            "pending": len(self._requests),
            "completed": len(self.completed),
            "ramulator_pending": self.simulation.pending,
            "command_stats": dict(sorted(self.command_stats.items())),
            "command_metrics": dict(sorted(self.command_metrics.items())),
        }
