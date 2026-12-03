"""Event-driven output-stationary PE array with finite FIFOs."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

from tvsim_core.lowering.gemm import GemmTile
from tvsim_core.engine.event import Accepted, EventPriority, Retry


@dataclass(frozen=True)
class PhaseRecord:
    tile_id: str
    phase: str
    start_ps: int
    end_ps: int
    cycles: int


@dataclass
class _QueuedTile:
    tile: GemmTile


class PEArray:
    """A single output-stationary systolic array.

    Accepted tiles occupy an input FIFO entry until their result enters the
    output FIFO.  Consequently both a busy array and a blocked output can
    propagate real credit-based backpressure to requesters.
    """

    def __init__(
        self,
        name: str = "pe_array",
        rows: int = 64,
        cols: int = 64,
        cycle_ps: int = 1_000,
        issue_queue_depth: int = 2,
        completion_queue_depth: int = 2,
        output_drain_cycles: int = 0,
        auto_drain_output: bool = True,
        body_cycle_multiplier: float = 1.0,
        element_bytes: int = 2,
        retain_history: bool = True,
    ) -> None:
        if not name:
            raise ValueError("name must be non-empty")
        if min(rows, cols, cycle_ps, issue_queue_depth, completion_queue_depth, element_bytes) <= 0:
            raise ValueError("array dimensions, cycle, FIFO depths and element_bytes must be positive")
        if output_drain_cycles < 0:
            raise ValueError("output_drain_cycles must be non-negative")
        if body_cycle_multiplier <= 0:
            raise ValueError("body_cycle_multiplier must be positive")
        self.name = name
        self.rows = rows
        self.cols = cols
        self.cycle_ps = cycle_ps
        self.issue_queue_depth = issue_queue_depth
        self.completion_queue_depth = completion_queue_depth
        self.output_drain_cycles = output_drain_cycles
        self.auto_drain_output = auto_drain_output
        self.body_cycle_multiplier = body_cycle_multiplier
        self.element_bytes = element_bytes
        self.retain_history = retain_history

        self._queue: list[_QueuedTile] = []
        self._active: _QueuedTile | None = None
        self._phase_index = 0
        self._phase_start_ps = 0
        self._completion_queue: list[str] = []
        self._credit_waiters: list[str] = []
        self._credit_sequence = 0
        self._dispatch_scheduled_at: int | None = None

        self.phase_records: list[PhaseRecord] = []
        self.completed_tiles: list[str] = []
        self.completed_tile_count = 0
        self.issue_stalls = 0
        self.completion_stalls = 0
        self.busy_cycles = 0
        self.local_sram_read_bytes = 0
        self.local_sram_write_bytes = 0
        self.rf_read_bytes = 0
        self.rf_write_bytes = 0

    @property
    def issue_occupancy(self) -> int:
        return len(self._queue) + (1 if self._active is not None else 0)

    @property
    def completion_occupancy(self) -> int:
        return len(self._completion_queue)

    def try_accept(self, request: Any, now_ps: int, kernel: Any):
        if not isinstance(request, GemmTile):
            raise TypeError("PEArray accepts GemmTile requests")
        if request.m_size <= 0 or request.n_size <= 0:
            raise ValueError("tile dimensions must be positive")
        if now_ps < kernel.now_ps:
            raise ValueError("cannot accept a request in the past")
        if self.issue_occupancy >= self.issue_queue_depth:
            self.issue_stalls += 1
            token = f"{self.name}.input_credit.{self._credit_sequence}"
            self._credit_sequence += 1
            kernel.token(token)
            self._credit_waiters.append(token)
            return Retry("pe_issue_queue_full", token, self.name)

        self._queue.append(_QueuedTile(request))
        self._schedule_dispatch(now_ps, kernel)
        return Accepted(request.completion_token)

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind == "dispatch":
            self._dispatch_scheduled_at = None
            self._dispatch(kernel)
        elif event.kind == "phase_complete":
            self._complete_phase(kernel)
        elif event.kind == "drain_output":
            self._drain_one(kernel)
        else:
            raise ValueError(f"unknown PEArray event: {event.kind}")

    def _schedule_dispatch(self, time_ps: int, kernel: Any) -> None:
        if self._dispatch_scheduled_at == time_ps:
            return
        self._dispatch_scheduled_at = time_ps
        kernel.schedule(time_ps, self.name, "dispatch", priority=EventPriority.ISSUE)

    def _dispatch(self, kernel: Any) -> None:
        if self._active is not None:
            return
        ready_index: int | None = None
        for index, entry in enumerate(self._queue):
            if all(kernel.token(token).ready for token in entry.tile.depends_on):
                ready_index = index
                break
        if ready_index is None:
            return
        self._active = self._queue.pop(ready_index)
        self._phase_index = 0
        self._schedule_current_phase(kernel)

    def _sub_tiles(self, tile: GemmTile):
        """Yield (sub_m, sub_n) rectangles that fit within the physical array."""
        for m_start in range(0, tile.m_size, self.rows):
            sub_m = min(self.rows, tile.m_size - m_start)
            for n_start in range(0, tile.n_size, self.cols):
                sub_n = min(self.cols, tile.n_size - n_start)
                yield sub_m, sub_n

    def _phases(self) -> tuple[tuple[str, int], ...]:
        assert self._active is not None
        tile = self._active.tile
        fill = body = drain = 0
        for _sub_m, _sub_n in self._sub_tiles(tile):
            # Each sub-tile is one physical array pass: charge the full
            # skew dimensions even when only part of the array is live. A
            # compressed macro tile retains the original number of K folds,
            # so fill/drain are charged once per represented fold.
            fill += (self.rows - 1) * tile.compressed_fold_count
            body += ceil(tile.k_size * self.body_cycle_multiplier)
            drain += (self.cols - 1) * tile.compressed_fold_count
        return (
            ("fill", fill),
            ("body", body),
            ("drain", drain),
        )

    def _schedule_current_phase(self, kernel: Any) -> None:
        phase, cycles = self._phases()[self._phase_index]
        self._phase_start_ps = kernel.now_ps
        kernel.schedule(
            kernel.now_ps + cycles * self.cycle_ps,
            self.name,
            "phase_complete",
            payload={
                "tile_id": self._active.tile.tile_id,
                "parent_op": self._active.tile.parent_op,
                "phase": phase,
            },
            priority=EventPriority.COMPLETION,
        )

    def _complete_phase(self, kernel: Any) -> None:
        if self._active is None:
            raise RuntimeError("phase completion without an active tile")
        phase, cycles = self._phases()[self._phase_index]
        if self.retain_history:
            self.phase_records.append(
                PhaseRecord(
                    self._active.tile.tile_id,
                    phase,
                    self._phase_start_ps,
                    kernel.now_ps,
                    cycles,
                )
            )
        self.busy_cycles += cycles
        self._phase_index += 1
        if self._phase_index < 3:
            self._schedule_current_phase(kernel)
            return
        self._commit_active(kernel)

    def _commit_active(self, kernel: Any) -> None:
        if self._active is None:
            return
        if len(self._completion_queue) >= self.completion_queue_depth:
            self.completion_stalls += 1
            return

        tile = self._active.tile
        # Expand macro tiles back into physical array passes for action counts.
        # ``k_size`` already covers all represented K folds, while the current
        # fine path writes one partial C tile per fold; retain both conventions
        # so coarse and fine lowering produce identical local/RF traffic.
        local_read = 0
        local_write = 0
        for sub_m, sub_n in self._sub_tiles(tile):
            local_read += (
                sub_m * tile.k_size + tile.k_size * sub_n
            ) * self.element_bytes
            local_write += (
                sub_m
                * sub_n
                * self.element_bytes
                * tile.compressed_fold_count
            )
        self.local_sram_read_bytes += local_read
        self.local_sram_write_bytes += local_write
        self.rf_read_bytes += local_read
        self.rf_write_bytes += local_write

        self._completion_queue.append(tile.tile_id)
        kernel.produce_token(tile.completion_token, tile)
        self.completed_tile_count += 1
        if self.retain_history:
            self.completed_tiles.append(tile.tile_id)
        self._active = None
        self._wake_input_waiters(kernel)

        if self.auto_drain_output:
            kernel.schedule(
                kernel.now_ps + self.output_drain_cycles * self.cycle_ps,
                self.name,
                "drain_output",
                priority=EventPriority.COMMIT,
            )
        self._schedule_dispatch(kernel.now_ps, kernel)

    def _drain_one(self, kernel: Any) -> str | None:
        if not self._completion_queue:
            return None
        tile_id = self._completion_queue.pop(0)
        # A result that could not enter the FIFO keeps the array occupied.
        if self._active is not None and self._phase_index >= 3:
            self._commit_active(kernel)
        return tile_id

    def pop_output(self, kernel: Any) -> str | None:
        """Consume one output and release a result blocked behind a full FIFO."""

        return self._drain_one(kernel)

    def _wake_input_waiters(self, kernel: Any) -> None:
        waiters, self._credit_waiters = self._credit_waiters, []
        for token in waiters:
            if not kernel.token(token).ready:
                kernel.produce_ephemeral_token(token)

    def snapshot(self) -> dict[str, Any]:
        return {
            "active": None if self._active is None else self._active.tile.tile_id,
            "issue_queue": [entry.tile.tile_id for entry in self._queue],
            "issue_occupancy": self.issue_occupancy,
            "completion_queue": list(self._completion_queue),
            "completed_tiles": list(self.completed_tiles),
            "completed_tile_count": self.completed_tile_count,
            "retain_history": self.retain_history,
            "busy_cycles": self.busy_cycles,
            "issue_stalls": self.issue_stalls,
            "completion_stalls": self.completion_stalls,
            "phase_records": [
                {
                    "tile_id": record.tile_id,
                    "phase": record.phase,
                    "start_ps": record.start_ps,
                    "end_ps": record.end_ps,
                    "cycles": record.cycles,
                }
                for record in self.phase_records
            ],
        }
