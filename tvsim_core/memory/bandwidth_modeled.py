"""Bandwidth-modeled memory backend with size-dependent latency.

Extends FixedLatencyMemory with a bandwidth term so that large transfers
incur proportionally longer latency:

    latency = max(fixed_latency_ps, ceil(size_bytes / bandwidth_bytes_per_ps))

This makes the 3D near-memory bandwidth advantage observable: HB-WMEM with
higher bandwidth fetches the same weights faster than LPDDR5, reducing
makespan when weight fetch is on the critical path.

When ``bandwidth_bytes_per_ps`` is ``None`` (default), the backend uses pure
fixed-latency behavior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from tvsim_core.memory.interface import MemoryRequest, accepted_token, complete_request
from tvsim_core.engine.event import Event, EventPriority, Retry


@dataclass(frozen=True)
class _PendingBW:
    request: MemoryRequest
    wakeup_token: str
    complete_at_ps: int


class BandwidthModeledMemory:
    """Fixed-latency memory with an optional bandwidth ceiling.

    Parameters
    ----------
    name:
        Component name used for event routing.
    latency_ps:
        Minimum (fixed) latency per request in picoseconds.
    max_outstanding:
        Maximum number of in-flight requests. When full, ``try_accept``
        returns a ``Retry`` tied to the earliest-completing request.
    bandwidth_bytes_per_ps:
        Sustained bandwidth in bytes per picosecond. When provided, the
        effective latency is ``max(latency_ps, ceil(size_bytes / bandwidth))``.
        When ``None``, the backend is pure fixed-latency (same as
        ``FixedLatencyMemory``).
    """

    def __init__(
        self,
        name: str,
        latency_ps: int,
        max_outstanding: int = 1,
        bandwidth_bytes_per_ps: float | None = None,
    ) -> None:
        if latency_ps < 0:
            raise ValueError("latency_ps must be non-negative")
        if max_outstanding <= 0:
            raise ValueError("max_outstanding must be positive")
        if bandwidth_bytes_per_ps is not None and bandwidth_bytes_per_ps <= 0:
            raise ValueError("bandwidth_bytes_per_ps must be positive or None")
        self.name = name
        self.latency_ps = latency_ps
        self.max_outstanding = max_outstanding
        self.bandwidth_bytes_per_ps = bandwidth_bytes_per_ps
        self._pending: dict[str, _PendingBW] = {}
        self._next_wakeup = 0
        self._busy_ps = 0

    @property
    def busy_ps(self) -> int:
        return self._busy_ps

    def _effective_latency_ps(self, size_bytes: int) -> int:
        if self.bandwidth_bytes_per_ps is None or size_bytes <= 0:
            return self.latency_ps
        bw_latency = math.ceil(size_bytes / self.bandwidth_bytes_per_ps)
        return max(self.latency_ps, bw_latency)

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
        latency = self._effective_latency_ps(request.size_bytes)
        complete_at = now_ps + latency
        self._pending[token] = _PendingBW(request, wakeup, complete_at)
        self._busy_ps += latency
        kernel.schedule(
            complete_at,
            self.name,
            "bw_memory_complete",
            token,
            priority=EventPriority.COMPLETION,
        )
        return accepted_token(request, self.name)

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind != "bw_memory_complete":
            raise ValueError(f"{self.name}: unknown event {event.kind}")
        pending = self._pending.pop(event.payload)
        complete_request(kernel, self.name, pending.request)
        kernel.produce_ephemeral_token(pending.wakeup_token)

    def snapshot(self) -> dict[str, Any]:
        return {
            "latency_ps": self.latency_ps,
            "max_outstanding": self.max_outstanding,
            "bandwidth_bytes_per_ps": self.bandwidth_bytes_per_ps,
            "outstanding": len(self._pending),
            "busy_ps": self._busy_ps,
        }
@dataclass(frozen=True)
class _QueuedRequest:
    request: MemoryRequest
    wakeup_token: str
    complete_at_ps: int


class BandwidthQueuedMemory:
    """Bandwidth-saturated memory with a FIFO service queue.

    Accepts all requests immediately (no backpressure) but services them
    sequentially through a single bandwidth-limited channel. Each request's
    service time is ``size_bytes / bandwidth_bytes_per_ps``, and requests
    complete one after another. This properly models bandwidth saturation:
    N simultaneous large requests take ``sum(sizes) / BW`` to complete,
    not ``max(sizes) / BW``.

    A small fixed latency is added to the first request's service time.

    This backend is designed for the dispatcher, which requires all memory
    requests to be immediately accepted (no Retry).

    Row-buffer model (optional)
    ----------------------------
    When ``row_size_bytes > 0`` the backend models DRAM row-buffer locality
    and bank-level parallelism instead of a single FIFO channel:

      * Each request is hashed to a bank via ``(address // row_size) % num_banks``.
      * Each bank has its own service timeline (``_bank_next_free``); requests
        to different banks overlap in time, modelling bank-level parallelism.
      * If the request's row matches the bank's last-served row, the request
        pays only the column-access service time (row hit).
      * Otherwise it pays ``row_miss_penalty_ps`` (PRE+ACT) on top, and the
        bank's last-served row is updated (row miss / conflict).
      * A cold bank (never served) pays ``row_act_penalty_ps`` (ACT only).

    This reproduces two physical effects that a pure bandwidth FIFO misses:
    row-buffer locality (effective bandwidth depends on access pattern) and
    bank parallelism (concurrent requests to different banks overlap). When
    ``row_size_bytes == 0`` (default) the aggregate single-FIFO model is used.
    """

    def __init__(
        self,
        name: str,
        latency_ps: int,
        bandwidth_bytes_per_ps: float,
        max_outstanding: int = 4096,
        *,
        row_size_bytes: int = 0,
        num_banks: int = 1,
        row_miss_penalty_ps: int = 0,
        row_act_penalty_ps: int | None = None,
        transaction_bytes: int = 0,
        column_gap_ps: int = 0,
        capacity_bytes: int | None = None,
        resident_bytes: int = 0,
    ) -> None:
        if latency_ps < 0:
            raise ValueError("latency_ps must be non-negative")
        if bandwidth_bytes_per_ps <= 0:
            raise ValueError("bandwidth_bytes_per_ps must be positive")
        if max_outstanding <= 0:
            raise ValueError("max_outstanding must be positive")
        if row_size_bytes < 0:
            raise ValueError("row_size_bytes must be non-negative")
        if num_banks <= 0:
            raise ValueError("num_banks must be positive")
        if row_size_bytes > 0 and row_miss_penalty_ps < 0:
            raise ValueError("row_miss_penalty_ps must be non-negative")
        if transaction_bytes < 0 or column_gap_ps < 0:
            raise ValueError("transaction_bytes and column_gap_ps must be non-negative")
        if capacity_bytes is not None and capacity_bytes < 0:
            raise ValueError("capacity_bytes must be non-negative or None")
        if resident_bytes < 0 or (capacity_bytes is not None and resident_bytes > capacity_bytes):
            raise ValueError("resident_bytes exceeds capacity_bytes")
        self.name = name
        self.latency_ps = latency_ps
        self.bandwidth_bytes_per_ps = bandwidth_bytes_per_ps
        self.max_outstanding = max_outstanding
        self.row_size_bytes = row_size_bytes
        self.num_banks = max(1, num_banks)
        self.row_miss_penalty_ps = row_miss_penalty_ps
        # Cold-bank ACT-only penalty defaults to half of miss (PRE+ACT): ACT ≈ nRCD,
        # miss ≈ nRP+nRCD, so ACT-only ≈ miss/2 when unspecified.
        self.row_act_penalty_ps = (
            row_act_penalty_ps
            if row_act_penalty_ps is not None
            else (row_miss_penalty_ps + 1) // 2
        )
        # Column-command pipeline model: each row of data is consumed in
        # ``row_size_bytes / transaction_bytes`` column bursts, the first pays
        # ``latency_ps`` (nCL+nBL) and the rest pipeline at ``column_gap_ps``
        # (nCCDS) per burst. When zero, the aggregate size/bandwidth formula is used.
        self.transaction_bytes = transaction_bytes
        self.column_gap_ps = column_gap_ps
        self.capacity_bytes = capacity_bytes
        self.resident_bytes = resident_bytes
        # Cumulative non-resident (streaming) read bytes since reset. Once this
        # exceeds the residual capacity (capacity_bytes - resident_bytes), each
        # further streaming byte pays an extra evict+reload round (×2 bandwidth),
        # modelling LPDDR5 thrash when weights + runtime traffic exceed capacity.
        self._streamed_bytes = 0
        self._queue: list[_QueuedRequest] = []
        self._next_wakeup = 0
        self._busy_ps = 0
        self._tick_scheduled = False
        # Row-buffer path state.
        self.row_hits = 0
        self.row_misses = 0
        self.row_cold = 0
        if row_size_bytes > 0:
            self._bank_last_row: list[int] = [-1] * self.num_banks
            self._bank_next_free: list[int] = [0] * self.num_banks
        else:
            self._next_free_ps = 0

    @property
    def busy_ps(self) -> int:
        return self._busy_ps

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        token = request.token(self.name)
        wakeup = f"{self.name}:credit:{self._next_wakeup}"
        self._next_wakeup += 1

        if self.row_size_bytes > 0:
            service_ps, complete_at = self._row_buffer_service(request, now_ps)
        else:
            service_ps = math.ceil(request.size_bytes / self.bandwidth_bytes_per_ps)
            service_ps = max(service_ps, self.latency_ps)
            start_ps = max(now_ps, self._next_free_ps)
            complete_at = start_ps + service_ps
            self._next_free_ps = complete_at

        # Capacity pressure penalty: if this backend has a finite capacity,
        # streaming reads beyond the residual capacity (capacity - resident)
        # pay an extra evict+reload round. The first ``residual`` bytes of
        # streaming traffic service at 1×; everything after pays 2× bandwidth.
        # Models LPDDR5 thrash when weights + runtime traffic exceed capacity.
        capacity_penalty_ps = 0
        if (
            self.capacity_bytes is not None
            and not request.is_write
            and self.resident_bytes < self.capacity_bytes
        ):
            residual = self.capacity_bytes - self.resident_bytes
            if self._streamed_bytes >= residual:
                # Already over threshold: entire request pays 2×.
                capacity_penalty_ps = service_ps
            else:
                cheap = residual - self._streamed_bytes
                expensive = max(0, request.size_bytes - cheap)
                capacity_penalty_ps = math.ceil(expensive / self.bandwidth_bytes_per_ps)
            self._streamed_bytes += request.size_bytes
            service_ps += capacity_penalty_ps
            complete_at += capacity_penalty_ps
            if self.row_size_bytes == 0:
                self._next_free_ps = complete_at
            else:
                for b in range(self.num_banks):
                    self._bank_next_free[b] += capacity_penalty_ps

        self._queue.append(_QueuedRequest(request, wakeup, complete_at))
        self._busy_ps += service_ps

        kernel.schedule(
            complete_at,
            self.name,
            "bw_queue_complete",
            token,
            priority=EventPriority.COMPLETION,
        )
        return accepted_token(request, self.name)

    def _row_buffer_service(self, request: MemoryRequest, now_ps: int) -> tuple[int, int]:
        """Per-bank service time with row hit/miss/cold and column pipeline.

        For requests larger than one row, the request is sliced into row-sized
        chunks that hash to banks round-robin (contiguous rows → round-robin
        banks). Each bank serves its chunks serially; banks run in parallel.
        Per-row service time uses the column pipeline when ``transaction_bytes``
        is set: ``latency_ps`` for the first column burst plus
        ``column_gap_ps`` for each subsequent burst in the row. Row miss/cold
        adds the activation penalty before the column pipeline.
        """
        size = request.size_bytes
        addr = request.address
        if self.row_size_bytes <= 0 or size <= self.row_size_bytes:
            return self._single_row_service(request, now_ps)
        # Multi-row request: distribute rows across banks analytically.
        rows_total = (size + self.row_size_bytes - 1) // self.row_size_bytes
        first_row = addr // self.row_size_bytes
        per_row_service = self._per_row_service_ps()
        # Each bank serves ceil(rows_total/num_banks) rows serially; banks parallel.
        per_bank_rows = (rows_total + self.num_banks - 1) // self.num_banks
        bank_service = per_bank_rows * per_row_service
        # Banks share a single data bus: total bytes cannot exceed peak bandwidth.
        bus_time = math.ceil(size / self.bandwidth_bytes_per_ps)
        # Activation overheads overlap with bus transfer when possible; the
        # request completes at the max of the two constraints.
        bank_service = max(bank_service, bus_time)
        # Update per-bank state for the last row landing on each touched bank.
        for b in range(min(self.num_banks, rows_total)):
            last_row_for_bank = first_row + ((rows_total - 1 - b) // self.num_banks) * self.num_banks + b
            self._bank_last_row[b] = last_row_for_bank
            self.row_misses += 1
        # Account cold vs miss for the first round.
        self.row_cold += sum(1 for b in range(min(self.num_banks, rows_total)) if self._bank_last_row[b] == -1)
        start_ps = max(now_ps, max(self._bank_next_free[b] for b in range(self.num_banks)))
        complete_at = start_ps + bank_service
        for b in range(self.num_banks):
            self._bank_next_free[b] = complete_at
        return bank_service, complete_at

    def _per_row_service_ps(self) -> int:
        """Service time for one row of column bursts (no act penalty)."""
        if self.transaction_bytes <= 0 or self.column_gap_ps <= 0:
            return max(self.latency_ps, math.ceil(self.row_size_bytes / self.bandwidth_bytes_per_ps))
        bursts = max(1, self.row_size_bytes // self.transaction_bytes)
        return self.latency_ps + (bursts - 1) * self.column_gap_ps

    def _single_row_service(self, request: MemoryRequest, now_ps: int) -> tuple[int, int]:
        row = request.address // self.row_size_bytes
        bank = row % self.num_banks
        last_row = self._bank_last_row[bank]
        col_service = self._per_row_service_ps() if self.transaction_bytes > 0 else max(
            self.latency_ps, math.ceil(request.size_bytes / self.bandwidth_bytes_per_ps)
        )
        if last_row == -1:
            penalty = self.row_act_penalty_ps
            self.row_cold += 1
            self._bank_last_row[bank] = row
        elif last_row == row:
            penalty = 0
            self.row_hits += 1
        else:
            penalty = self.row_miss_penalty_ps
            self.row_misses += 1
            self._bank_last_row[bank] = row
        service_ps = col_service + penalty
        start_ps = max(now_ps, self._bank_next_free[bank])
        complete_at = start_ps + service_ps
        self._bank_next_free[bank] = complete_at
        return service_ps, complete_at

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind != "bw_queue_complete":
            raise ValueError(f"{self.name}: unknown event {event.kind}")
        # Find and remove the matching queued request.
        for i, qr in enumerate(self._queue):
            if qr.request.token(self.name) == event.payload:
                self._queue.pop(i)
                # Note: resident_bytes is set at config time (weight preload);
                # runtime writes are streaming activations/outputs, not resident.
                # Do NOT accumulate them — that would inflate resident and
                # disable the capacity penalty.
                complete_request(kernel, self.name, qr.request)
                return
        raise ValueError(f"{self.name}: unknown completion token {event.payload}")

    def snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "latency_ps": self.latency_ps,
            "bandwidth_bytes_per_ps": self.bandwidth_bytes_per_ps,
            "queue_len": len(self._queue),
            "busy_ps": self._busy_ps,
        }
        if self.row_size_bytes > 0:
            snap.update({
                "row_size_bytes": self.row_size_bytes,
                "num_banks": self.num_banks,
                "row_miss_penalty_ps": self.row_miss_penalty_ps,
                "row_hits": self.row_hits,
                "row_misses": self.row_misses,
                "row_cold": self.row_cold,
                "hit_rate": (
                    self.row_hits / max(1, self.row_hits + self.row_misses + self.row_cold)
                ),
            })
        else:
            snap["next_free_ps"] = self._next_free_ps
        if self.capacity_bytes is not None:
            snap["capacity_bytes"] = self.capacity_bytes
            snap["resident_bytes"] = self.resident_bytes
            snap["streamed_bytes"] = self._streamed_bytes
        return snap
