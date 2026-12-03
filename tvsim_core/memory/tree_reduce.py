"""Hierarchical partial-sum reduction with FIFO and backpressure.

The model separates three timing quantities that are easy to conflate:

- per-sender link serialization (128 GB/s in the main candidate);
- aggregate NoC bandwidth (2.048 TB/s) and bisection bandwidth;
- receiver FIFO occupancy and per-core vector consumption.

A four-level tree transfers the same algorithmic bytes as a single-root
reduction, but each receiver accepts only one peer per level.  Output buffers
are held by the producer until its last chunk is accepted.  A receiving FIFO
returns credit only after its bytes have been consumed by the vector unit.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from tvsim_core.engine.event import Accepted, Event, EventPriority, Retry


@dataclass(frozen=True)
class TreeReduceConfig:
    cores: int = 16
    levels: int = 4
    link_bandwidth_gbs: float = 128.0
    aggregate_bandwidth_gbs: float = 2048.0
    bisection_bandwidth_gbs: float = 512.0
    vector_fp32_per_cycle: int = 256
    cycle_ps: int = 1000
    fifo_bytes: int = 4096
    chunk_bytes: int = 4096
    router_latency_ps: int = 8000

    def __post_init__(self) -> None:
        if self.cores != 1 << self.levels:
            raise ValueError("tree levels must satisfy cores == 2**levels")
        if min(self.link_bandwidth_gbs, self.aggregate_bandwidth_gbs,
               self.bisection_bandwidth_gbs, self.vector_fp32_per_cycle,
               self.cycle_ps, self.fifo_bytes, self.chunk_bytes) <= 0:
            raise ValueError("tree-reduce parameters must be positive")
        if self.chunk_bytes > self.fifo_bytes:
            raise ValueError("chunk cannot exceed FIFO capacity")

    @classmethod
    def main_candidate(cls) -> "TreeReduceConfig":
        # 4 KiB = 2x the 2 KiB credit round-trip BDP: 128 GB/s
        # x (2 x 8 ns) x 2.  Root accumulation reuses the output buffer.
        return cls()


@dataclass(frozen=True)
class TreeReduceTask:
    request_id: str
    partial_bytes: int
    output_elements: int
    output_bytes: int
    completion_token: str

    def __post_init__(self) -> None:
        if not self.request_id or not self.completion_token:
            raise ValueError("request_id and completion_token are required")
        if min(self.partial_bytes, self.output_elements, self.output_bytes) <= 0:
            raise ValueError("reduction sizes must be positive")


@dataclass
class _ActiveReduction:
    task: TreeReduceTask
    level: int = 0
    level_start_ps: int = 0
    level_records: list[dict[str, int]] = field(default_factory=list)
    collect_bytes: int = 0


class TreeReduceEngine:
    """One active reduction plus a finite task queue and receiver FIFO."""

    def __init__(self, name: str, config: TreeReduceConfig,
                 queue_depth: int = 2) -> None:
        if queue_depth <= 0:
            raise ValueError("queue_depth must be positive")
        self.name = name
        self.config = config
        self.queue_depth = queue_depth
        self._queue: deque[TreeReduceTask] = deque()
        self._active: _ActiveReduction | None = None
        self._credit_waiters: deque[str] = deque()
        self._credit_sequence = 0
        self.busy_ps = 0
        self.completed_tasks = 0
        self.queue_stalls = 0
        self.fifo_stalls = 0
        self.max_fifo_occupancy = 0
        self.max_queue_occupancy = 0
        self.collect_bytes = 0
        self.output_bytes = 0
        self._last_levels: list[dict[str, int]] = []

    def try_accept(self, task: TreeReduceTask, now_ps: int, kernel: Any):
        if not isinstance(task, TreeReduceTask):
            raise TypeError("TreeReduceEngine accepts TreeReduceTask")
        if now_ps < kernel.now_ps:
            raise ValueError("cannot accept a task in the past")
        if len(self._queue) >= self.queue_depth:
            self.queue_stalls += 1
            blocker = f"{self.name}.queue_credit.{self._credit_sequence}"
            self._credit_sequence += 1
            kernel.token(blocker)
            self._credit_waiters.append(blocker)
            return Retry("tree_reduce_queue_full", blocker, self.name)
        self._queue.append(task)
        self.max_queue_occupancy = max(self.max_queue_occupancy, len(self._queue))
        self._dispatch(kernel)
        return Accepted(task.completion_token)

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind == "reduce_level":
            self._run_level(kernel)
        elif event.kind == "reduce_complete":
            self._complete(kernel)
        else:
            raise ValueError(f"{self.name}: unknown event {event.kind}")

    def _dispatch(self, kernel: Any) -> None:
        if self._active is not None or not self._queue:
            return
        task = self._queue.popleft()
        if self._credit_waiters:
            blocker = self._credit_waiters.popleft()
            if not kernel.token(blocker).ready:
                kernel.produce_ephemeral_token(blocker)
        self._active = _ActiveReduction(task, level_start_ps=kernel.now_ps)
        kernel.schedule(kernel.now_ps, self.name, "reduce_level",
                        priority=EventPriority.DISPATCH)

    def _run_level(self, kernel: Any) -> None:
        active = self._active
        if active is None:
            raise RuntimeError("reduce_level without an active reduction")
        cfg = self.config
        task = active.task
        senders = cfg.cores // (2 ** (active.level + 1))
        level_bytes = senders * task.partial_bytes
        # The first two levels are row-local.  The final two column levels
        # cross one bisection in the conservative mapping.
        bisection_bytes = level_bytes if active.level >= cfg.levels - 2 else 0
        sender_ps = math.ceil(
            task.partial_bytes / (cfg.link_bandwidth_gbs * 1e-3)
        )
        aggregate_ps = math.ceil(
            level_bytes / (cfg.aggregate_bandwidth_gbs * 1e-3)
        )
        bisection_ps = math.ceil(
            bisection_bytes / (cfg.bisection_bandwidth_gbs * 1e-3)
        ) if bisection_bytes else 0
        transfer_ps = max(sender_ps, aggregate_ps, bisection_ps)
        fifo = self._consume_fifo(active.level_start_ps)
        complete_ps = max(
            active.level_start_ps + transfer_ps + cfg.router_latency_ps,
            fifo["last_consume_ps"],
        )
        active.collect_bytes += level_bytes
        active.level_records.append({
            "level": active.level,
            "start_ps": active.level_start_ps,
            "complete_ps": complete_ps,
            "bytes": level_bytes,
            "bisection_bytes": bisection_bytes,
            "sender_ps": sender_ps,
            "aggregate_ps": aggregate_ps,
            "bisection_ps": bisection_ps,
            "fifo_stalls": fifo["stalls"],
            "max_fifo_occupancy": fifo["max_occupancy"],
        })
        active.level += 1
        if active.level < cfg.levels:
            active.level_start_ps = complete_ps
            kernel.schedule(complete_ps, self.name, "reduce_level",
                            priority=EventPriority.DISPATCH)
            return
        return_ps = math.ceil(
            task.output_bytes / (cfg.aggregate_bandwidth_gbs * 1e-3)
        )
        kernel.schedule(complete_ps + return_ps, self.name, "reduce_complete",
                        priority=EventPriority.COMPLETION)

    def _consume_fifo(self, start_ps: int) -> dict[str, int]:
        """Closed-form FIFO occupancy; O(1) even for full-layer tensors."""
        cfg = self.config
        task = self._active.task
        vector_gbs = cfg.vector_fp32_per_cycle * 4 * 1000 / cfg.cycle_ps
        chunks = math.ceil(task.partial_bytes / cfg.chunk_bytes)
        last_chunk = task.partial_bytes % cfg.chunk_bytes or cfg.chunk_bytes
        slow = vector_gbs < cfg.link_bandwidth_gbs
        stalls = max(0, chunks - 1) if slow else 0
        if slow:
            # Once the FIFO fills, the vector consumer is the steady-rate
            # limiter and the sender is backpressured to that rate.
            last_consume_ps = start_ps + math.ceil(
                task.partial_bytes / (vector_gbs * 1e-3)
            )
            max_occupancy = cfg.fifo_bytes
        else:
            last_consume_ps = start_ps + math.ceil(
                task.partial_bytes / (cfg.link_bandwidth_gbs * 1e-3)
                + last_chunk / (vector_gbs * 1e-3)
            )
            max_occupancy = min(cfg.chunk_bytes, cfg.fifo_bytes)
        self.fifo_stalls += stalls
        self.max_fifo_occupancy = max(self.max_fifo_occupancy, max_occupancy)
        return {"last_consume_ps": last_consume_ps, "stalls": stalls,
                "max_occupancy": max_occupancy}

    def _complete(self, kernel: Any) -> None:
        active = self._active
        if active is None:
            raise RuntimeError("reduce_complete without an active reduction")
        task = active.task
        self.busy_ps += kernel.now_ps - active.level_records[0]["start_ps"]
        self.completed_tasks += 1
        self.collect_bytes += active.collect_bytes
        self.output_bytes += task.output_bytes
        self._last_levels = active.level_records
        self._active = None
        kernel.produce_token(task.completion_token)
        self._dispatch(kernel)

    def snapshot(self) -> dict[str, Any]:
        return {
            "queue_occupancy": len(self._queue),
            "active": None if self._active is None else self._active.task.request_id,
            "completed_tasks": self.completed_tasks,
            "busy_ps": self.busy_ps,
            "queue_stalls": self.queue_stalls,
            "fifo_stalls": self.fifo_stalls,
            "max_fifo_occupancy": self.max_fifo_occupancy,
            "collect_bytes": self.collect_bytes,
            "output_bytes": self.output_bytes,
            "last_levels": self._last_levels,
            "config": {
                "link_bandwidth_gbs": self.config.link_bandwidth_gbs,
                "aggregate_bandwidth_gbs": self.config.aggregate_bandwidth_gbs,
                "bisection_bandwidth_gbs": self.config.bisection_bandwidth_gbs,
                "fifo_bytes": self.config.fifo_bytes,
                "vector_fp32_per_cycle": self.config.vector_fp32_per_cycle,
            },
        }
