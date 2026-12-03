"""DMA burst engine that splits large MemoryRequests into backend transactions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from tvsim_core.memory.interface import (
    MemoryPort,
    MemoryRequest,
    accepted_token,
    complete_request,
)
from tvsim_core.engine.event import Accepted, EventPriority, Retry


@dataclass
class _PendingDMA:
    original_request: MemoryRequest
    total: int
    completed: int = 0


class DMAEngine:
    """Split a large logical memory request into fixed-size backend transactions.

    The engine is itself a ``MemoryPort``: callers submit byte-addressed requests
    of arbitrary size, and the engine emits sub-requests no larger than the
    backend's ``transaction_bytes``.  The original request's completion token is
    produced only after every sub-request has completed.

    Backpressure is handled by queueing pending sub-requests and retrying on
    ``dma_tick`` events.  This keeps the dispatcher code free of burst-geometry
    details.
    """

    def __init__(
        self,
        name: str,
        backend: MemoryPort,
        transaction_bytes: int,
        max_outstanding: int | None = None,
    ) -> None:
        if transaction_bytes <= 0:
            raise ValueError("transaction_bytes must be positive")
        if max_outstanding is not None and max_outstanding <= 0:
            raise ValueError("max_outstanding must be positive when set")
        self.name = name
        self.backend = backend
        self.transaction_bytes = transaction_bytes
        # Optional cap on sub-requests in flight at the backend.  Ramulator2's
        # FRFCFS scheduler scans its request queue every tick, so C++ tick
        # cost grows with queue depth; capping in-flight requests keeps ticks
        # cheap.  For saturated sequential streams a cap well above the
        # latency bandwidth product leaves completion timing unchanged
        # (paired evidence: model_validation/evidence/llm_perf_opt_check.json).
        # None preserves the original unlimited behaviour.
        self.max_outstanding = max_outstanding
        self._inflight = 0
        self._queue: deque[tuple[MemoryRequest, int]] = deque()
        self._pending: dict[str, _PendingDMA] = {}
        self._tick_scheduled = False

    @property
    def busy_ps(self) -> int:
        return self.backend.busy_ps

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        self._queue.append((request, 0))
        self._schedule_tick(now_ps, kernel)
        return accepted_token(request, self.name)

    def register_backends(self, kernel: Any) -> None:
        """Register the wrapped backend so it can schedule its own events."""
        kernel.register(self.backend)
        if hasattr(self.backend, "register_backends"):
            self.backend.register_backends(kernel)

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind == "dma_tick":
            self._tick_scheduled = False
            if self._dispatch(kernel):
                self._schedule_tick(kernel.now_ps, kernel)
        elif event.kind in {"dma_sub_complete", "dma_sub_complete_batch"}:
            # Batched delivery (RamulatorMemory groups one tick's completions
            # into a single event); each payload is one original-request token.
            payloads = (
                event.payload
                if event.kind == "dma_sub_complete_batch"
                else (event.payload.payload,)
            )
            for original_token in payloads:
                pending = self._pending[original_token]
                pending.completed += 1
                self._inflight -= 1
                if pending.completed == pending.total:
                    self._complete(original_token, kernel)
            if self._queue or self._pending:
                self._schedule_tick(kernel.now_ps, kernel)
        else:
            raise ValueError(f"unknown DMAEngine event: {event.kind}")

    def _schedule_tick(self, time_ps: int, kernel: Any) -> None:
        if not self._tick_scheduled:
            self._tick_scheduled = True
            kernel.schedule(
                time_ps,
                self.name,
                "dma_tick",
                priority=EventPriority.ISSUE,
            )

    def _dispatch(self, kernel: Any) -> bool:
        made_progress = False
        while self._queue:
            if (
                self.max_outstanding is not None
                and self._inflight >= self.max_outstanding
            ):
                break
            request, next_index = self._queue[0]
            original_token = request.token(self.name)
            if next_index == 0:
                total = (request.size_bytes + self.transaction_bytes - 1) // self.transaction_bytes
                self._pending[original_token] = _PendingDMA(request, total)
            else:
                total = self._pending[original_token].total

            sub = self._make_sub(request, next_index)
            result = self.backend.try_accept(sub, kernel.now_ps, kernel)
            if isinstance(result, Accepted):
                self._inflight += 1
                next_index += 1
                made_progress = True
                if next_index == total:
                    self._queue.popleft()
                else:
                    self._queue[0] = (request, next_index)
            else:
                # Backend is full; stop dispatching until a sub-request completes
                # and frees capacity.  With nothing in flight no completion will
                # come (e.g. a vertical-channel limiter rejecting an idle die
                # sim while its shared bus is saturated), so subscribe to the
                # backend's wakeup token for the retry tick.
                if self._inflight == 0 and isinstance(result, Retry):
                    kernel.schedule_after_token(
                        result.wakeup_token,
                        self.name,
                        "dma_tick",
                        priority=EventPriority.ISSUE,
                    )
                break
        return made_progress

    def _make_sub(self, request: MemoryRequest, index: int) -> MemoryRequest:
        offset = index * self.transaction_bytes
        return MemoryRequest(
            request_id=f"{request.request_id}.dma{index}",
            address=request.address + offset,
            size_bytes=self.transaction_bytes,
            is_write=request.is_write,
            completion_token=f"{request.token(self.name)}.dma{index}",
            completion_target=self.name,
            completion_kind="dma_sub_complete",
            completion_payload=request.token(self.name),
            produce_completion_token=False,
            memory_space=request.memory_space,
        )

    def _complete(self, original_token: str, kernel: Any) -> None:
        pending = self._pending.pop(original_token)
        complete_request(kernel, self.name, pending.original_request)

    def snapshot(self) -> dict[str, Any]:
        return {
            "transaction_bytes": self.transaction_bytes,
            "queued": len(self._queue),
            "pending": len(self._pending),
            "backend": self.backend.snapshot(),
        }

    def __getattr__(self, name: str) -> Any:
        """Expose backend attributes (e.g. technology, latency_ps) transparently."""
        return getattr(self.backend, name)
