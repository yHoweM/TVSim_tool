"""Bursting DMA engine with bounded outstanding transactions."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from tvsim_core.memory.interface import MemoryCompletion, MemoryRequest, accepted_token, complete_request
from tvsim_core.engine.event import Accepted, Event, EventPriority, Retry


@dataclass
class _Transfer:
    request: MemoryRequest
    bursts: tuple[MemoryRequest, ...]
    next_burst: int = 0
    outstanding: set[str] = field(default_factory=set)
    completed: int = 0
    retry_scheduled: bool = False


class DMAEngine:
    def __init__(
        self,
        name: str,
        downstream: Any,
        burst_bytes: int,
        max_outstanding: int,
        queue_depth: int = 1,
        setup_latency_ps: int = 0,
        stall_tracker: Any = None,
    ) -> None:
        if burst_bytes <= 0 or max_outstanding <= 0 or queue_depth <= 0:
            raise ValueError("DMA sizing parameters must be positive")
        if setup_latency_ps < 0:
            raise ValueError("setup_latency_ps must be non-negative")
        self.name = name
        self.downstream = downstream
        self.burst_bytes = burst_bytes
        self.max_outstanding = max_outstanding
        self.queue_depth = queue_depth
        self.setup_latency_ps = setup_latency_ps
        self.stall_tracker = stall_tracker
        self._active: dict[str, _Transfer] = {}
        self._sequence = 0
        # Keep the global in-flight burst limit O(1) to query.  This is
        # semantically equivalent to summing each transfer's outstanding set,
        # but the latter becomes prohibitively expensive for large event
        # traces because it is queried on every issue/completion event.
        self._outstanding_burst_count = 0

    def split_request(self, request: MemoryRequest) -> tuple[MemoryRequest, ...]:
        bursts = []
        offset = 0
        while offset < request.size_bytes:
            address = request.address + offset
            bytes_to_boundary = self.burst_bytes - (address % self.burst_bytes)
            size = min(bytes_to_boundary, request.size_bytes - offset)
            bursts.append(
                MemoryRequest(
                    request_id=f"{request.request_id}.burst{len(bursts)}",
                    address=address,
                    size_bytes=size,
                    is_write=request.is_write,
                    memory_space=request.memory_space,
                )
            )
            offset += size
        return tuple(bursts)

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        if len(self._active) >= self.queue_depth:
            blocker = next(iter(self._active.values())).request.token(self.name)
            retry = Retry("dma-queue-full", blocker, self.name)
            self._record_stall(retry, now_ps)
            return retry

        token = request.token(self.name)
        if token in self._active:
            raise ValueError(f"duplicate DMA transfer token: {token}")
        transfer = _Transfer(request, self.split_request(request))
        self._active[token] = transfer
        kernel.schedule(
            now_ps + self.setup_latency_ps,
            self.name,
            "dma_issue",
            token,
            priority=EventPriority.ISSUE,
        )
        transfer.retry_scheduled = True
        return accepted_token(request, self.name)

    submit = try_accept

    def _record_stall(self, retry: Retry, now_ps: int) -> None:
        if self.stall_tracker is not None:
            self.stall_tracker.record(self.name, retry, now_ps)

    @property
    def outstanding_bursts(self) -> int:
        return self._outstanding_burst_count

    def _issue(self, token: str, kernel: Any) -> None:
        transfer = self._active[token]
        transfer.retry_scheduled = False
        while (
            transfer.next_burst < len(transfer.bursts)
            and self.outstanding_bursts < self.max_outstanding
        ):
            index = transfer.next_burst
            raw = transfer.bursts[index]
            burst_token = f"{self.name}:burst:{self._sequence}"
            self._sequence += 1
            burst = replace(
                raw,
                completion_token=burst_token,
                completion_target=self.name,
                completion_kind="dma_burst_complete",
                produce_completion_token=False,
            )
            result = self.downstream.try_accept(burst, kernel.now_ps, kernel)
            if isinstance(result, Retry):
                self._record_stall(result, kernel.now_ps)
                if not transfer.retry_scheduled:
                    kernel.schedule_after_token(
                        result.wakeup_token,
                        self.name,
                        "dma_issue",
                        token,
                        priority=EventPriority.ISSUE,
                    )
                    transfer.retry_scheduled = True
                return
            if not isinstance(result, Accepted):
                raise TypeError("downstream returned an invalid acceptance result")
            transfer.next_burst += 1
            transfer.outstanding.add(burst_token)
            self._outstanding_burst_count += 1

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind == "dma_issue":
            if event.payload in self._active:
                self._issue(event.payload, kernel)
            return
        if event.kind == "dma_burst_complete":
            completion = event.payload
            if not isinstance(completion, MemoryCompletion):
                raise TypeError("DMA completion payload must be MemoryCompletion")
            burst_token = completion.request.token(self.downstream.name)
            owner_token, transfer = next(
                (token, item)
                for token, item in self._active.items()
                if burst_token in item.outstanding
            )
            transfer.outstanding.remove(burst_token)
            self._outstanding_burst_count -= 1
            if self._outstanding_burst_count < 0:
                raise RuntimeError(f"{self.name}: outstanding burst count underflow")
            transfer.completed += 1
            if transfer.completed == len(transfer.bursts):
                self._active.pop(owner_token)
                complete_request(kernel, self.name, transfer.request)
            for token, active in tuple(self._active.items()):
                if self.outstanding_bursts >= self.max_outstanding:
                    break
                if active.next_burst < len(active.bursts) and not active.retry_scheduled:
                    self._issue(token, kernel)
            return
        raise ValueError(f"{self.name}: unknown event {event.kind}")

    def snapshot(self) -> dict[str, Any]:
        return {
            "burst_bytes": self.burst_bytes,
            "max_outstanding": self.max_outstanding,
            "active_transfers": len(self._active),
            "outstanding_bursts": self.outstanding_bursts,
        }
