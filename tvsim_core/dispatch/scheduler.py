"""Tile-to-core assignment schedulers for the multi-core resource graph."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Protocol

from tvsim_core.lowering.task_stream import StreamingAssignment


class Scheduler(Protocol):
    """Maps each task in a lowered operator to a core index."""

    name: str

    def assign(self, operator: Any) -> dict[str, int] | StreamingAssignment:
        """Return ``{task_id: core_id}`` for every task in *operator*."""

    def reset(self) -> None:
        """Clear per-block scheduling state (if any)."""


def _task_id(task: Any) -> str:
    return getattr(task, "tile_id", None) or getattr(task, "instruction_id", None) or ""


class RoundRobinScheduler:
    """Spread independent work across cores, serialise dependent chains.

    GEMM tiles sharing the same ``output_tile`` (an M/N rectangle) form a
    K-fold dependency chain and are pinned to one core so that the chain's
    completion tokens stay local.  Independent output tiles are distributed
    round-robin across cores, giving near-linear speed-up on parallel GEMMs
    while avoiding artificial cross-core synchronisation cost.

    Vector instructions follow their explicit ``depends_on`` chain to the
    root; roots are distributed round-robin.
    """

    def __init__(self, num_cores: int, *, name: str = "round_robin") -> None:
        if num_cores <= 0:
            raise ValueError("num_cores must be positive")
        self.num_cores = num_cores
        self.name = name
        self._next_group = 0

    def reset(self) -> None:
        self._next_group = 0

    def assign(self, operator: Any) -> dict[str, int] | StreamingAssignment:
        if operator.task_stream is not None:
            assignment = StreamingAssignment(
                operator.task_stream,
                self.num_cores,
                self._next_group,
            )
            self._next_group += operator.task_stream.group_count
            return assignment
        if operator.kind == "gemm":
            return self._assign_gemm(operator)
        if operator.kind == "attention":
            return self._assign_mixed(operator)
        return self._assign_vector(operator)

    def _assign_mixed(self, operator: Any) -> dict[str, int]:
        """Pin every local producer-consumer component to one core."""

        tasks = tuple(operator.tasks)
        task_ids = tuple(_task_id(task) for task in tasks)
        parent = {task_id: task_id for task_id in task_ids}

        def find(task_id: str) -> str:
            while parent[task_id] != task_id:
                parent[task_id] = parent[parent[task_id]]
                task_id = parent[task_id]
            return task_id

        def union(left: str, right: str) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        task_by_token = {
            getattr(task, "completion_token", ""): _task_id(task) for task in tasks
        }
        schedule = operator.task_memory_schedule
        if schedule is None:
            raise ValueError(f"{operator.op_id}: mixed operator has no task schedule")
        for task_schedule in schedule.tasks:
            for operand in task_schedule.operands:
                if operand.producer_task_id is not None:
                    union(task_schedule.task_id, operand.producer_task_id)
        for task in tasks:
            task_id = _task_id(task)
            for token in getattr(task, "depends_on", ()):
                producer = task_by_token.get(token)
                if producer is not None:
                    union(task_id, producer)

        core_by_group: dict[str, int] = {}
        assignment: dict[str, int] = {}
        for task_id in task_ids:
            group = find(task_id)
            if group not in core_by_group:
                core_by_group[group] = self._next_group % self.num_cores
                self._next_group += 1
            assignment[task_id] = core_by_group[group]
        return assignment

    def _assign_gemm(self, operator: Any) -> dict[str, int]:
        groups: dict[tuple[int, int], list[Any]] = defaultdict(list)
        order: list[tuple[int, int]] = []
        for task in operator.tasks:
            key = task.output_tile
            if key not in groups:
                order.append(key)
            groups[key].append(task)
        assignment: dict[str, int] = {}
        for key in order:
            core = self._next_group % self.num_cores
            self._next_group += 1
            for task in groups[key]:
                assignment[_task_id(task)] = core
        return assignment

    def _assign_vector(self, operator: Any) -> dict[str, int]:
        tasks = tuple(operator.tasks)
        task_ids = tuple(_task_id(task) for task in tasks)
        parent = {task_id: task_id for task_id in task_ids}

        def find(task_id: str) -> str:
            while parent[task_id] != task_id:
                parent[task_id] = parent[parent[task_id]]
                task_id = parent[task_id]
            return task_id

        def union(left: str, right: str) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        producer_by_register = {
            register: _task_id(task)
            for task in tasks
            for register in getattr(task, "writes", ())
        }
        task_by_token = {
            getattr(task, "completion_token", ""): _task_id(task) for task in tasks
        }
        for task in tasks:
            task_id = _task_id(task)
            for register in getattr(task, "reads", ()):
                producer = producer_by_register.get(register)
                if producer is not None:
                    union(task_id, producer)
            for token in getattr(task, "depends_on", ()):
                producer = task_by_token.get(token)
                if producer is not None:
                    union(task_id, producer)

        core_by_group: dict[str, int] = {}
        assignment: dict[str, int] = {}
        for task_id in task_ids:
            group = find(task_id)
            if group not in core_by_group:
                core_by_group[group] = self._next_group % self.num_cores
                self._next_group += 1
            assignment[task_id] = core_by_group[group]
        return assignment


class SerialScheduler:
    """Pin every task to core 0 — the control for serial-dep scaling tests."""

    def __init__(self, num_cores: int = 1, *, name: str = "serial") -> None:
        self.num_cores = num_cores
        self.name = name

    def reset(self) -> None:
        pass

    def assign(self, operator: Any) -> dict[str, int] | StreamingAssignment:
        if operator.task_stream is not None:
            return StreamingAssignment(
                operator.task_stream,
                self.num_cores,
                0,
                serial=True,
            )
        return {_task_id(task): 0 for task in operator.tasks}
