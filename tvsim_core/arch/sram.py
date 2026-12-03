"""Banked SRAM timing and capacity model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tvsim_core.memory.interface import MemoryRequest, accepted_token, complete_request
from tvsim_core.engine.event import Event, EventPriority, Retry


@dataclass(frozen=True)
class _BankEntry:
    request: MemoryRequest
    wakeup_token: str
    complete_at_ps: int
    # Set when this entry is one bank's aggregated share of a cross-bank
    # request; the shared completion token fires only after every touched
    # bank group completes.
    group_token: str | None = None


class BankedSRAM:
    def __init__(
        self,
        name: str,
        capacity_bytes: int,
        num_banks: int,
        latency_ps: int,
        bank_queue_depth: int = 16,
        interleave_bytes: int = 1,
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        if num_banks <= 0 or latency_ps < 0 or bank_queue_depth <= 0:
            raise ValueError("invalid SRAM timing or banking parameter")
        if interleave_bytes <= 0:
            raise ValueError("interleave_bytes must be positive")
        self.name = name
        self.capacity_bytes = capacity_bytes
        self.num_banks = num_banks
        self.latency_ps = latency_ps
        self.bank_queue_depth = bank_queue_depth
        self.interleave_bytes = interleave_bytes
        self._banks: list[list[_BankEntry]] = [[] for _ in range(num_banks)]
        self._next_wakeup = 0
        self._group_pending: dict[str, int] = {}
        self.capacity_retry_count = 0
        self.read_bytes = 0
        self.write_bytes = 0
        # In-flight (live) byte occupancy over the accept→complete residency
        # window; the peak is the tightest measured lower bound on the SRAM
        # working set a capacity-constrained schedule would need.
        self.live_bytes = 0
        self.live_read_bytes = 0
        self.live_write_bytes = 0
        self.live_bytes_peak = 0
        self.live_bytes_peak_ps: int | None = None

    def _track_accept(self, request: MemoryRequest, now_ps: int) -> None:
        self.live_bytes += request.size_bytes
        if request.is_write:
            self.live_write_bytes += request.size_bytes
        else:
            self.live_read_bytes += request.size_bytes
        if self.live_bytes > self.live_bytes_peak:
            self.live_bytes_peak = self.live_bytes
            self.live_bytes_peak_ps = now_ps

    def _track_release(self, request: MemoryRequest) -> None:
        self.live_bytes -= request.size_bytes
        if request.is_write:
            self.live_write_bytes -= request.size_bytes
        else:
            self.live_read_bytes -= request.size_bytes

    def bank_for(self, address: int) -> int:
        return (address // self.interleave_bytes) % self.num_banks

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        # Capacity is audited, not enforced (mirrors GlobalSRAM): staging
        # traffic and bank-serialization timing already encode the capacity
        # pressure, so oversized requests are accepted and counted.
        if request.address + request.size_bytes > self.capacity_bytes:
            self.capacity_retry_count += 1

        first_stripe = request.address // self.interleave_bytes
        last_stripe = (request.address + request.size_bytes - 1) // self.interleave_bytes
        first_bank = first_stripe % self.num_banks
        if first_stripe == last_stripe:
            return self._accept_single_stripe(request, now_ps, kernel, first_bank)
        return self._accept_cross_bank(request, now_ps, kernel, first_stripe, last_stripe)

    def _accept_single_stripe(self, request: MemoryRequest, now_ps: int, kernel: Any, bank: int):
        queue = self._banks[bank]
        if len(queue) >= self.bank_queue_depth:
            return Retry("bank-queue-full", queue[0].wakeup_token, f"{self.name}:bank{bank}")
        self._enqueue(request, bank, 1, now_ps, kernel, group_token=None)
        self._track_accept(request, now_ps)
        if request.is_write:
            self.write_bytes += request.size_bytes
        else:
            self.read_bytes += request.size_bytes
        return accepted_token(request, self.name)

    def _accept_cross_bank(
        self,
        request: MemoryRequest,
        now_ps: int,
        kernel: Any,
        first_stripe: int,
        last_stripe: int,
    ):
        """Accept a multi-stripe request atomically with per-bank aggregation.

        Each touched bank receives ONE aggregated entry covering its ``k``
        stripes, completing ``k * latency_ps`` after the bank becomes free.
        This preserves, exactly, the per-bank serialization tails and the
        request's effective completion time (max over touched banks) that a
        per-stripe submission would produce, while emitting one event per
        touched bank instead of one event per stripe.
        """
        stripe_counts: dict[int, int] = {}
        total_stripes = last_stripe - first_stripe + 1
        start_bank = first_stripe % self.num_banks
        base = total_stripes // self.num_banks
        rem = total_stripes % self.num_banks
        for i in range(self.num_banks):
            cnt = base + (1 if i < rem else 0)
            if cnt > 0:
                bank = (start_bank + i) % self.num_banks
                stripe_counts[bank] = cnt

        # Atomicity: every touched bank must have a free slot first.
        for bank in stripe_counts:
            queue = self._banks[bank]
            if len(queue) >= self.bank_queue_depth:
                return Retry("bank-queue-full", queue[0].wakeup_token, f"{self.name}:bank{bank}")

        group_token = request.token(self.name)
        self._group_pending[group_token] = len(stripe_counts)
        for bank, count in stripe_counts.items():
            self._enqueue(request, bank, count, now_ps, kernel, group_token=group_token)

        # A cross-bank request is counted once: it stays live from accept
        # until its last touched bank completes (the group completion below).
        self._track_accept(request, now_ps)
        if request.is_write:
            self.write_bytes += request.size_bytes
        else:
            self.read_bytes += request.size_bytes
        return accepted_token(request, self.name)

    def _enqueue(
        self,
        request: MemoryRequest,
        bank: int,
        stripe_count: int,
        now_ps: int,
        kernel: Any,
        group_token: str | None,
    ) -> int:
        queue = self._banks[bank]
        start_ps = max(now_ps, queue[-1].complete_at_ps if queue else now_ps)
        complete_at = start_ps + stripe_count * self.latency_ps
        wakeup = f"{self.name}:bank{bank}:credit:{self._next_wakeup}"
        self._next_wakeup += 1
        queue.append(_BankEntry(request, wakeup, complete_at, group_token))
        kernel.schedule(
            complete_at,
            self.name,
            "sram_complete",
            (bank, wakeup),
            priority=EventPriority.COMPLETION,
        )
        return complete_at

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind != "sram_complete":
            raise ValueError(f"{self.name}: unknown event {event.kind}")
        bank, wakeup = event.payload
        queue = self._banks[bank]
        if not queue or queue[0].wakeup_token != wakeup:
            raise RuntimeError(f"{self.name}: bank completion order corrupted")
        entry = queue.pop(0)
        if entry.group_token is None:
            self._track_release(entry.request)
            complete_request(kernel, self.name, entry.request, {"bank": bank})
            kernel.produce_ephemeral_token(entry.wakeup_token)
            return
        kernel.produce_ephemeral_token(entry.wakeup_token)
        remaining = self._group_pending[entry.group_token] - 1
        if remaining > 0:
            self._group_pending[entry.group_token] = remaining
            return
        del self._group_pending[entry.group_token]
        self._track_release(entry.request)
        complete_request(kernel, self.name, entry.request)

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "num_banks": self.num_banks,
            "bank_depths": [len(queue) for queue in self._banks],
            "bank_busy_until_ps": [
                queue[-1].complete_at_ps if queue else None for queue in self._banks
            ],
            "capacity_retry_count": self.capacity_retry_count,
            "read_bytes": self.read_bytes,
            "write_bytes": self.write_bytes,
            "live_bytes": self.live_bytes,
            "live_read_bytes": self.live_read_bytes,
            "live_write_bytes": self.live_write_bytes,
            "live_bytes_peak": self.live_bytes_peak,
            "live_bytes_peak_ps": self.live_bytes_peak_ps,
        }
