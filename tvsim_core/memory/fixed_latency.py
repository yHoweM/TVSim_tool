"""Fixed-latency memory backend with finite request capacity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tvsim_core.memory.interface import MemoryRequest, accepted_token, complete_request
from tvsim_core.engine.event import Event, EventPriority, Retry


@dataclass(frozen=True)
class _Pending:
    request: MemoryRequest
    wakeup_token: str
    complete_at_ps: int


class FixedLatencyMemory:
    def __init__(self, name: str, latency_ps: int, max_outstanding: int = 1) -> None:
        if latency_ps < 0:
            raise ValueError("latency_ps must be non-negative")
        if max_outstanding <= 0:
            raise ValueError("max_outstanding must be positive")
        self.name = name
        self.latency_ps = latency_ps
        self.max_outstanding = max_outstanding
        self._pending: dict[str, _Pending] = {}
        self._next_wakeup = 0
        self._busy_ps = 0
        self.read_bytes = 0
        self.write_bytes = 0

    @property
    def busy_ps(self) -> int:
        return self._busy_ps

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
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
        complete_at = now_ps + self.latency_ps
        self._pending[token] = _Pending(request, wakeup, complete_at)
        self._busy_ps += self.latency_ps
        if request.is_write:
            self.write_bytes += request.size_bytes
        else:
            self.read_bytes += request.size_bytes
        kernel.schedule(
            complete_at,
            self.name,
            "fixed_latency_complete",
            token,
            priority=EventPriority.COMPLETION,
        )
        return accepted_token(request, self.name)

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind != "fixed_latency_complete":
            raise ValueError(f"{self.name}: unknown event {event.kind}")
        pending = self._pending.pop(event.payload)
        complete_request(kernel, self.name, pending.request)
        kernel.produce_ephemeral_token(pending.wakeup_token)

    def snapshot(self) -> dict[str, Any]:
        return {
            "latency_ps": self.latency_ps,
            "max_outstanding": self.max_outstanding,
            "outstanding": len(self._pending),
            "busy_ps": self._busy_ps,
            "read_bytes": self.read_bytes,
            "write_bytes": self.write_bytes,
        }
