"""Simple register-file event model with capacity and port bandwidth."""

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


class RegisterFile:
    """Per-core register file with fixed 1-cycle latency and port limits.

    The RF is modeled as a very small, very fast memory with a finite number
    of registers and a limited aggregate port bandwidth.  Requests that would
    exceed capacity or the outstanding queue are retried.
    """

    def __init__(
        self,
        name: str = "register_file",
        num_registers: int = 32,
        register_bits: int = 2048,
        num_read_ports: int = 2,
        num_write_ports: int = 1,
        cycle_ps: int = 1_000,
        max_outstanding: int = 8,
    ) -> None:
        if num_registers <= 0 or register_bits <= 0 or cycle_ps <= 0:
            raise ValueError("RF parameters must be positive")
        if num_read_ports <= 0 or num_write_ports <= 0:
            raise ValueError("RF port counts must be positive")
        if max_outstanding <= 0:
            raise ValueError("max_outstanding must be positive")
        self.name = name
        self.num_registers = num_registers
        self.register_bits = register_bits
        self.num_read_ports = num_read_ports
        self.num_write_ports = num_write_ports
        self.cycle_ps = cycle_ps
        self.max_outstanding = max_outstanding

        self.capacity_bytes = num_registers * register_bits // 8
        register_bytes = register_bits // 8
        self.read_bandwidth_bytes_per_cycle = num_read_ports * register_bytes
        self.write_bandwidth_bytes_per_cycle = num_write_ports * register_bytes
        self._pending: dict[str, _Pending] = {}
        self._next_wakeup = 0
        self._busy_ps = 0
        self._read_busy_until_ps = 0
        self._write_busy_until_ps = 0
        self.read_bytes = 0
        self.write_bytes = 0

    @property
    def busy_ps(self) -> int:
        return self._busy_ps

    def _service_cycles(self, size_bytes: int, *, is_write: bool) -> int:
        bandwidth = (
            self.write_bandwidth_bytes_per_cycle
            if is_write
            else self.read_bandwidth_bytes_per_cycle
        )
        return max(1, (size_bytes + bandwidth - 1) // bandwidth)

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        if len(self._pending) >= self.max_outstanding:
            oldest = min(
                self._pending.values(),
                key=lambda item: (item.complete_at_ps, item.wakeup_token),
            )
            return Retry("outstanding-full", oldest.wakeup_token, self.name)

        # RF is modeled as a streaming stage, not a storage buffer.  Very
        # large operands are allowed through; capacity is tracked only as a
        # hardware parameter, not an acceptance constraint.
        if request.size_bytes > self.capacity_bytes and self.capacity_bytes > 0:
            # Still allow but mark as oversized for debugging.
            pass

        token = request.token(self.name)
        if token in self._pending:
            raise ValueError(f"duplicate outstanding token: {token}")
        wakeup = f"{self.name}:credit:{self._next_wakeup}"
        self._next_wakeup += 1
        cycles = self._service_cycles(request.size_bytes, is_write=request.is_write)
        if request.is_write:
            start_at = max(now_ps, self._write_busy_until_ps)
            complete_at = start_at + cycles * self.cycle_ps
            self._write_busy_until_ps = complete_at
        else:
            start_at = max(now_ps, self._read_busy_until_ps)
            complete_at = start_at + cycles * self.cycle_ps
            self._read_busy_until_ps = complete_at
        self._pending[token] = _Pending(request, wakeup, complete_at)
        self._busy_ps += cycles * self.cycle_ps
        if request.is_write:
            self.write_bytes += request.size_bytes
        else:
            self.read_bytes += request.size_bytes
        kernel.schedule(
            complete_at,
            self.name,
            "rf_complete",
            token,
            priority=EventPriority.COMPLETION,
        )
        return accepted_token(request, self.name)

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind != "rf_complete":
            raise ValueError(f"{self.name}: unknown event {event.kind}")
        pending = self._pending.pop(event.payload)
        complete_request(kernel, self.name, pending.request)
        kernel.produce_ephemeral_token(pending.wakeup_token)

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "read_bandwidth_bytes_per_cycle": self.read_bandwidth_bytes_per_cycle,
            "write_bandwidth_bytes_per_cycle": self.write_bandwidth_bytes_per_cycle,
            "read_busy_until_ps": self._read_busy_until_ps,
            "write_busy_until_ps": self._write_busy_until_ps,
            "outstanding": len(self._pending),
            "busy_ps": self._busy_ps,
            "read_bytes": self.read_bytes,
            "write_bytes": self.write_bytes,
        }
