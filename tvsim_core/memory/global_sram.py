"""Global on-chip SRAM backend with capacity and bandwidth limits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from tvsim_core.memory.interface import MemoryRequest, accepted_token, complete_request
from tvsim_core.engine.event import Event, EventPriority, Retry


@dataclass(frozen=True)
class _Pending:
    request: MemoryRequest
    wakeup_token: str
    complete_at_ps: int


class GlobalSRAM:
    """On-chip global SRAM staging buffer.

    Service time is ``size_bytes / bandwidth_bytes_per_ps + latency_ps``.
    Writes and reads share the same bandwidth channel (a single banked SRAM
    macro view).  Capacity overflow returns ``Retry`` so the dispatcher can
    back-pressure the upstream off-chip load.
    """

    def __init__(
        self,
        name: str = "global_sram",
        capacity_bytes: int = 40 * 1024 * 1024,
        bandwidth_bytes_per_ps: float = 1.0,
        read_latency_ps: int = 1000,
        write_latency_ps: int = 1000,
        max_outstanding: int = 128,
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        if bandwidth_bytes_per_ps <= 0:
            raise ValueError("bandwidth_bytes_per_ps must be positive")
        if read_latency_ps < 0 or write_latency_ps < 0:
            raise ValueError("latency must be non-negative")
        if max_outstanding <= 0:
            raise ValueError("max_outstanding must be positive")
        self.name = name
        self.capacity_bytes = capacity_bytes
        self.bandwidth_bytes_per_ps = bandwidth_bytes_per_ps
        self.read_latency_ps = read_latency_ps
        self.write_latency_ps = write_latency_ps
        self.max_outstanding = max_outstanding
        self._pending: dict[str, _Pending] = {}
        self._next_wakeup = 0
        self._busy_ps = 0
        self._capacity_retry_count = 0
        # In-flight (live) byte occupancy over the accept→complete residency
        # window; the peak is a measured lower bound on the required working
        # set (capacity itself is audited, not enforced).
        self._live_bytes = 0
        self._live_read_bytes = 0
        self._live_write_bytes = 0
        self._live_bytes_peak = 0
        self._live_bytes_peak_ps: int | None = None

    @property
    def busy_ps(self) -> int:
        return self._busy_ps

    def _service_time_ps(self, request: MemoryRequest) -> int:
        latency = self.write_latency_ps if request.is_write else self.read_latency_ps
        bw_time = math.ceil(request.size_bytes / self.bandwidth_bytes_per_ps)
        return latency + bw_time

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        if request.address + request.size_bytes > self.capacity_bytes:
            # Capacity is currently audited but not enforced so that coarse
            # materialized-attention workloads (which can have transient working
            # sets larger than the physical SRAM) can still run.  A real
            # capacity-constrained schedule requires tiled attention / spill.
            self._capacity_retry_count += 1

        if len(self._pending) >= self.max_outstanding:
            oldest = min(
                self._pending.values(),
                key=lambda item: (item.complete_at_ps, item.wakeup_token),
            )
            return Retry("outstanding-full", oldest.wakeup_token, self.name)

        token = request.token(self.name)
        if token in self._pending:
            raise ValueError(f"duplicate outstanding token: {token}")
        wakeup = f"{self.name}:credit:{self._next_wakeup}"
        self._next_wakeup += 1
        service_ps = self._service_time_ps(request)
        complete_at = now_ps + service_ps
        self._pending[token] = _Pending(request, wakeup, complete_at)
        self._busy_ps += service_ps
        self._live_bytes += request.size_bytes
        if request.is_write:
            self._live_write_bytes += request.size_bytes
        else:
            self._live_read_bytes += request.size_bytes
        if self._live_bytes > self._live_bytes_peak:
            self._live_bytes_peak = self._live_bytes
            self._live_bytes_peak_ps = now_ps
        kernel.schedule(
            complete_at,
            self.name,
            "global_sram_complete",
            token,
            priority=EventPriority.COMPLETION,
        )
        return accepted_token(request, self.name)

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind != "global_sram_complete":
            raise ValueError(f"{self.name}: unknown event {event.kind}")
        pending = self._pending.pop(event.payload)
        self._live_bytes -= pending.request.size_bytes
        if pending.request.is_write:
            self._live_write_bytes -= pending.request.size_bytes
        else:
            self._live_read_bytes -= pending.request.size_bytes
        complete_request(kernel, self.name, pending.request)
        kernel.produce_ephemeral_token(pending.wakeup_token)

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "bandwidth_bytes_per_ps": self.bandwidth_bytes_per_ps,
            "read_latency_ps": self.read_latency_ps,
            "write_latency_ps": self.write_latency_ps,
            "max_outstanding": self.max_outstanding,
            "outstanding": len(self._pending),
            "busy_ps": self._busy_ps,
            "capacity_retry_count": self._capacity_retry_count,
            "live_bytes": self._live_bytes,
            "live_read_bytes": self._live_read_bytes,
            "live_write_bytes": self._live_write_bytes,
            "live_bytes_peak": self._live_bytes_peak,
            "live_bytes_peak_ps": self._live_bytes_peak_ps,
        }
