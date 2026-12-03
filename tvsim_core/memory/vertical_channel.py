"""Vertical-channel shared-interface limiter (Step 2, gate G10).

Physical contract (2026-10-20 vertical-channel freeze):
a 3D-DRAM channel is a vertical slice across the 4 stacked dies — 4 die
segments of 128 MiB share ONE 1024-pin, 64 GB/s interface.  Dies multiply
capacity, never bandwidth.  Ramulator2 models each die segment as an
independent controller (its per-segment timing is the quantity the P2'
thermal tiering derates), so the interface sharing is enforced in software:
one token bucket per vertical channel, consulted by every die segment's
limiter before a transaction is forwarded to its Ramulator simulation.

Modeling scope (first order):
acceptance-level token bucket ≈ data-bus serialization across the 4 segments
of a channel.  Command-level cross-segment arbitration (a real shared
controller's FRFCFS across stacked banks) is NOT modeled — each segment keeps
its own Ramulator controller, scheduler and refresh.  A single bucket serves
reads and writes (the bus is shared, not duplicated per direction).

Liveness: ``DMAEngine`` retries a rejected sub-request on its next
``dma_tick``, which a completion re-arms only while the DMA has sub-requests
in flight.  A rejection with nothing in flight would strand the DMA queue,
so a rejection here (a) returns a ``Retry`` whose wakeup token is produced
by the limiter's own ``bus_credit`` event at the bucket-refill time, and
(b) is picked up by ``DMAEngine._dispatch``'s token subscription.  The
optional ``on_forward`` hook re-arms the bundle tick coordinator whenever a
(late, post-retry) forward lands in an idle die sim.
"""

from __future__ import annotations

from typing import Any, Callable

from tvsim_core.engine.event import Accepted, EventPriority, Retry
from tvsim_core.memory.dram3d import (
    DRAM3D_TRANSACTION_BYTES,
    VERTICAL_CHANNEL_BW_BYTES_PER_PS,
)
from tvsim_core.memory.interface import MemoryPort, MemoryRequest


class SharedChannelBus:
    """Token bucket for one vertical channel's shared interface.

    ``available_bytes`` refills linearly at ``rate_bytes_per_ps`` up to
    ``capacity_bytes`` and is debited only when a request is actually
    accepted by the downstream simulation.  One instance per vertical
    channel is shared by the limiters of all 4 die segments of that channel.
    """

    def __init__(
        self,
        rate_bytes_per_ps: float = VERTICAL_CHANNEL_BW_BYTES_PER_PS,
        capacity_bytes: int = 4 * DRAM3D_TRANSACTION_BYTES,
    ) -> None:
        if rate_bytes_per_ps <= 0:
            raise ValueError("rate_bytes_per_ps must be positive")
        self.rate_bytes_per_ps = rate_bytes_per_ps
        self.capacity_bytes = capacity_bytes
        self.available_bytes = float(capacity_bytes)
        self.last_refill_ps = 0

    def refill(self, now_ps: int) -> None:
        if now_ps <= self.last_refill_ps:
            return
        self.available_bytes = min(
            float(self.capacity_bytes),
            self.available_bytes
            + (now_ps - self.last_refill_ps) * self.rate_bytes_per_ps,
        )
        self.last_refill_ps = now_ps


class VerticalChannelLimiter:
    """MemoryPort inserting vertical-channel interface sharing below a DMA.

    Chain: (bundle/tiered port) -> DMAEngine -> VerticalChannelLimiter ->
    RamulatorMemory.  All limiters of one core's die sims hold references to
    that core's ``SharedChannelBus`` instances; the channel of a request is
    decoded from the simulation-local address as
    ``(address // transaction_bytes) % num_channels``, which matches the
    Ramulator2 CacheLineInterleave channel mapping bit-for-bit.

    ``interface_aggregation=False`` makes the limiter transparent (no token
    check): the approximate per-die-independent-IO behaviour, retained as an
    A/B sensitivity arm.
    """

    def __init__(
        self,
        name: str,
        backend: MemoryPort,
        buses: list[SharedChannelBus],
        *,
        num_channels: int,
        transaction_bytes: int = DRAM3D_TRANSACTION_BYTES,
        interface_aggregation: bool = True,
        on_forward: Callable[[int, Any], None] | None = None,
    ) -> None:
        if num_channels <= 0:
            raise ValueError("num_channels must be positive")
        if num_channels > len(buses):
            raise ValueError("num_channels exceeds the bus count")
        self.name = name
        self._backend = backend
        self._buses = buses
        self._num_channels = num_channels
        self._transaction_bytes = transaction_bytes
        self._aggregation = interface_aggregation
        self._on_forward = on_forward
        self._credit_sequence = 0
        # Audit counter (evidence probes): interface-limited rejections.
        self.rejected_requests = 0

    def channel_of(self, address: int) -> int:
        return (address // self._transaction_bytes) % self._num_channels

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        backend = self._backend
        if not self._aggregation:
            return backend.try_accept(request, now_ps, kernel)
        bus = self._buses[self.channel_of(request.address)]
        bus.refill(now_ps)
        if bus.available_bytes >= request.size_bytes:
            result = backend.try_accept(request, now_ps, kernel)
            if isinstance(result, Accepted):
                # Debit only on real acceptance (a Retry from the simulation
                # moved no data).
                bus.available_bytes -= request.size_bytes
                if self._on_forward is not None:
                    self._on_forward(now_ps, kernel)
            return result
        # Insufficient interface credit: reject; the wakeup token becomes
        # ready once the bucket can cover this request (plus 1 ps of float
        # slack), so a stalled DMA retries at the earliest useful time.
        wait_ps = (
            int((request.size_bytes - bus.available_bytes) / bus.rate_bytes_per_ps)
            + 1
        )
        token = f"{self.name}.bus_credit.{self._credit_sequence}"
        self._credit_sequence += 1
        kernel.schedule(
            now_ps + wait_ps,
            self.name,
            "bus_credit",
            token,
            priority=EventPriority.COMPLETION,
        )
        self.rejected_requests += 1
        return Retry("vertical_channel_bus_saturated", token, self.name)

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind != "bus_credit":
            raise ValueError(f"unknown VerticalChannelLimiter event: {event.kind}")
        kernel.produce_ephemeral_token(event.payload)

    def register_backends(self, kernel: Any) -> None:
        kernel.register(self._backend)
        if hasattr(self._backend, "register_backends"):
            self._backend.register_backends(kernel)

    def __getattr__(self, name: str) -> Any:
        """Expose backend attributes (busy_ps, read_bytes, snapshot, ...)."""
        return getattr(self.__dict__["_backend"], name)
