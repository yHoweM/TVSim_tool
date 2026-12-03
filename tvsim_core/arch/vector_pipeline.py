"""Latency/II-aware event-driven vector pipeline with a scoreboard."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from tvsim_core.lowering.vector import VectorInstruction
from tvsim_core.engine.event import Accepted, EventPriority, Retry


@dataclass(frozen=True)
class VectorIssueRecord:
    instruction_id: str
    opcode: str
    issue_ps: int
    complete_ps: int


class _QueueEntry:
    __slots__ = ("entry_id", "instruction", "dependencies")

    def __init__(
        self, entry_id: int, instruction: VectorInstruction, dependencies: tuple[str, ...]
    ) -> None:
        self.entry_id = entry_id
        self.instruction = instruction
        self.dependencies = dependencies


class VectorPipeline:
    """Vector issue queue with per-opcode II and register RAW/WAW hazards."""

    def __init__(
        self,
        name: str = "vector_pipeline",
        cycle_ps: int = 1_000,
        queue_depth: int = 16,
        element_bytes: int = 2,
        max_in_flight: int = 4,
        retain_history: bool = True,
    ) -> None:
        if not name or cycle_ps <= 0 or queue_depth <= 0 or element_bytes <= 0 or max_in_flight <= 0:
            raise ValueError("name, cycle_ps, queue_depth, element_bytes and max_in_flight must be positive")
        self.name = name
        self.cycle_ps = cycle_ps
        self.queue_depth = queue_depth
        self.element_bytes = element_bytes
        self.max_in_flight = max_in_flight
        self.retain_history = retain_history
        self._queue: dict[int, _QueueEntry] = {}
        self._next_entry_id = 0
        self._ready_by_opcode: dict[str, deque[int]] = {}
        self._pending_count: dict[int, int] = {}
        self._blocked_by: dict[str, set[int]] = {}
        self._active: dict[str, VectorInstruction] = {}
        self._register_writers: dict[str, str] = {}
        self._unit_next_issue_ps: dict[str, int] = {}
        self._credit_waiters: list[str] = []
        self._credit_sequence = 0
        self._dispatch_scheduled_at: int | None = None
        self.issue_records: list[VectorIssueRecord] = []
        self.completed_instructions: list[str] = []
        self.completed_instruction_count = 0
        self._busy_ps = 0
        self.queue_stalls = 0
        self.scoreboard_stalls = 0
        self.ii_stalls = 0
        self.local_sram_read_bytes = 0
        self.local_sram_write_bytes = 0
        self.rf_read_bytes = 0
        self.rf_write_bytes = 0

    @property
    def queue_occupancy(self) -> int:
        return len(self._queue)

    @property
    def busy_ps(self) -> int:
        return self._busy_ps

    def try_accept(self, request: Any, now_ps: int, kernel: Any):
        if not isinstance(request, VectorInstruction):
            raise TypeError("VectorPipeline accepts VectorInstruction requests")
        if now_ps < kernel.now_ps:
            raise ValueError("cannot accept a request in the past")
        if len(self._queue) >= self.queue_depth:
            self.queue_stalls += 1
            token = f"{self.name}.queue_credit.{self._credit_sequence}"
            self._credit_sequence += 1
            kernel.token(token)
            self._credit_waiters.append(token)
            return Retry("vector_issue_queue_full", token, self.name)

        dependencies = list(request.depends_on)
        for register in (*request.reads, *request.writes):
            writer = self._register_writers.get(register)
            if writer is not None:
                dependencies.append(writer)
        dependencies = tuple(dict.fromkeys(dependencies))
        entry_id = self._next_entry_id
        self._next_entry_id += 1
        self._queue[entry_id] = _QueueEntry(entry_id, request, dependencies)
        for register in request.writes:
            self._register_writers[register] = request.completion_token

        pending = 0
        for token in dependencies:
            if not kernel.token(token).ready:
                pending += 1
                self._blocked_by.setdefault(token, set()).add(entry_id)
        if pending:
            self._pending_count[entry_id] = pending
        else:
            self._ready_by_opcode.setdefault(request.opcode, deque()).append(entry_id)

        self._schedule_dispatch(now_ps, kernel)
        return Accepted(request.completion_token)

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind == "dispatch":
            self._dispatch_scheduled_at = None
            self._dispatch(kernel)
        elif event.kind == "complete":
            self._complete(str(event.payload["token"]), kernel)
        else:
            raise ValueError(f"unknown VectorPipeline event: {event.kind}")

    def _schedule_dispatch(self, time_ps: int, kernel: Any) -> None:
        if self._dispatch_scheduled_at is None or time_ps < self._dispatch_scheduled_at:
            self._dispatch_scheduled_at = time_ps
            kernel.schedule(time_ps, self.name, "dispatch", priority=EventPriority.ISSUE)

    def _dispatch(self, kernel: Any) -> None:
        now = kernel.now_ps
        issued_any = False

        # Enforce max in-flight vector instructions.
        if len(self._active) >= self.max_in_flight:
            return

        for opcode, eids in self._ready_by_opcode.items():
            if not eids:
                continue
            if len(self._active) >= self.max_in_flight:
                break
            next_issue = self._unit_next_issue_ps.get(opcode, 0)
            if next_issue > now:
                continue
            entry_id = eids.popleft()
            entry = self._queue.pop(entry_id)
            self._issue(entry.instruction, kernel)
            self._unit_next_issue_ps[opcode] = (
                now + entry.instruction.ii_cycles * self.cycle_ps
            )
            issued_any = True

        if issued_any:
            if self._queue:
                self._schedule_dispatch(kernel.now_ps, kernel)
            return

        if not self._queue:
            return

        ready_count = sum(len(eids) for eids in self._ready_by_opcode.values())
        if ready_count:
            self.ii_stalls += ready_count
            next_wakeup = min(
                self._unit_next_issue_ps[opcode]
                for opcode, eids in self._ready_by_opcode.items()
                if eids
            )
            self._schedule_dispatch(next_wakeup, kernel)
        else:
            self.scoreboard_stalls += 1

    def _issue(self, instruction: VectorInstruction, kernel: Any) -> None:
        token = instruction.completion_token
        complete_ps = kernel.now_ps + instruction.latency_cycles * self.cycle_ps
        self._active[token] = instruction
        self._busy_ps += complete_ps - kernel.now_ps
        if self.retain_history:
            self.issue_records.append(
                VectorIssueRecord(
                    instruction.instruction_id,
                    instruction.opcode,
                    kernel.now_ps,
                    complete_ps,
                )
            )
        kernel.schedule(
            complete_ps,
            self.name,
            "complete",
            payload={"token": token},
            priority=EventPriority.COMPLETION,
        )
        self._wake_queue_waiters(kernel)

    def _complete(self, token: str, kernel: Any) -> None:
        instruction = self._active.pop(token)
        # Model local SRAM and register-file traffic for this instruction.
        # Each read register supplies ``elements`` values and each write
        # register consumes ``elements`` values.
        local_read = instruction.elements * len(instruction.reads) * self.element_bytes
        local_write = instruction.elements * len(instruction.writes) * self.element_bytes
        self.local_sram_read_bytes += local_read
        self.local_sram_write_bytes += local_write
        self.rf_read_bytes += local_read
        self.rf_write_bytes += local_write

        kernel.produce_token(token, instruction)
        self.completed_instruction_count += 1
        if self.retain_history:
            self.completed_instructions.append(instruction.instruction_id)
        for register in instruction.writes:
            if self._register_writers.get(register) == token:
                del self._register_writers[register]

        for entry_id in self._blocked_by.pop(token, ()):
            count = self._pending_count[entry_id] - 1
            if count == 0:
                del self._pending_count[entry_id]
                opcode = self._queue[entry_id].instruction.opcode
                self._ready_by_opcode.setdefault(opcode, deque()).append(entry_id)
            else:
                self._pending_count[entry_id] = count

        if self._queue:
            self._schedule_dispatch(kernel.now_ps, kernel)

    def _wake_queue_waiters(self, kernel: Any) -> None:
        waiters, self._credit_waiters = self._credit_waiters, []
        for token in waiters:
            if not kernel.token(token).ready:
                kernel.produce_ephemeral_token(token)

    def snapshot(self) -> dict[str, Any]:
        return {
            "queue": [
                entry.instruction.instruction_id for entry in self._queue.values()
            ],
            "active": sorted(
                instruction.instruction_id for instruction in self._active.values()
            ),
            "scoreboard": dict(sorted(self._register_writers.items())),
            "unit_next_issue_ps": dict(sorted(self._unit_next_issue_ps.items())),
            "completed_instructions": list(self.completed_instructions),
            "completed_instruction_count": self.completed_instruction_count,
            "busy_ps": self.busy_ps,
            "retain_history": self.retain_history,
            "queue_stalls": self.queue_stalls,
            "scoreboard_stalls": self.scoreboard_stalls,
            "ii_stalls": self.ii_stalls,
            "issue_records": [
                {
                    "instruction_id": record.instruction_id,
                    "opcode": record.opcode,
                    "issue_ps": record.issue_ps,
                    "complete_ps": record.complete_ps,
                }
                for record in self.issue_records
            ],
        }
