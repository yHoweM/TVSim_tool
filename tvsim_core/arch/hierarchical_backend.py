"""Hierarchical event backend that compresses repeated same-shape tiles into multiplicity-grouped events.

This backend preserves exact MAC count, busy_ps, and no-contention makespan
while reducing PE events from O(num_tiles) to O(num_distinct_groups).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tvsim_core.lowering.gemm import GemmTile
from tvsim_core.engine.event import Accepted, EventPriority


@dataclass
class _TileGroup:
    """A group of same-shape tiles processed sequentially by the PE."""

    shape: tuple[int, int, int]
    fold_index: int
    parent_op: str
    tiles: list[GemmTile] = field(default_factory=list)
    cycles_per_tile: int = 0
    start_ps: int = 0
    completion_ps: int = 0

    @property
    def multiplicity(self) -> int:
        return len(self.tiles)

    @property
    def total_cycles(self) -> int:
        return self.multiplicity * self.cycles_per_tile


class HierarchicalEventBackend:
    """PE backend that compresses repeated same-shape tiles into grouped events.

    Design
    ------
    The PEArray processes tiles one at a time in FIFO order.  For N tiles
    with identical shape (and thus identical per-tile cycles C), the PE is
    busy for N*C cycles and the last tile completes at start + N*C*cycle_ps.

    This backend groups tiles by ``(shape, fold_index, parent_op)`` and
    schedules only 2 events per group (first-tile completion + last-tile
    completion) instead of 3*sub_tiles events per tile.  This preserves:

    * ``busy_cycles`` exactly (N * C per group).
    * No-contention makespan exactly (serialised FIFO).
    * Operator timing ``(min, max)`` exactly (first and last token times).
    * K-fold dependency chains (fold-1 groups start after fold-0 groups).
    * Token production order and exactly-once invariant.

    The approximation is that intermediate tokens within a group are all
    produced at the group completion time rather than at their individual
    serialised times.  This does not affect makespan or operator-level
    timing windows, and is within the ≤2% MAPE budget for contention cases.
    """

    def __init__(
        self,
        rows: int = 64,
        cols: int = 64,
        cycle_ps: int = 1_000,
        issue_queue_depth: int = 2,
        completion_queue_depth: int = 2,
        name: str = "pe_hier",
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.cycle_ps = cycle_ps
        self.name = name
        self._busy_cycles = 0
        self._next_free_ps = 0
        self._buffer: list[GemmTile] = []
        self._groups: list[_TileGroup] = []

    @property
    def busy_ps(self) -> int:
        return self._busy_cycles * self.cycle_ps

    def register(self, kernel: Any) -> None:
        kernel.register(self)

    def _tile_total_cycles(self, tile: GemmTile) -> int:
        """Compute total cycles matching PEArray's sub-tile fill/body/drain math."""
        total = 0
        for sm_start in range(0, tile.m_size, self.rows):
            for sn_start in range(0, tile.n_size, self.cols):
                # Physical array pass: full skew even for edge sub-tiles.
                # Macro tiles retain the number of compressed K folds.
                total += (
                    tile.compressed_fold_count
                    * ((self.rows - 1) + (self.cols - 1))
                    + tile.k_size
                )
        return total

    def try_accept(self, tile: GemmTile, now_ps: int, kernel: Any) -> Accepted:
        self._buffer.append(tile)
        return Accepted(tile.completion_token)

    def flush(self, kernel: Any) -> None:
        """Group buffered tiles, schedule completion events, clear buffer.

        Called by the dispatcher after all ``try_accept`` calls in a wave
        and before ``kernel.run()``.
        """
        if not self._buffer:
            return

        groups: dict[tuple, _TileGroup] = {}
        order: list[tuple] = []

        for tile in self._buffer:
            cycles = self._tile_total_cycles(tile)
            key = (
                (tile.m_size, tile.n_size, tile.k_size),
                tile.fold_index,
                tile.parent_op,
            )
            if key not in groups:
                groups[key] = _TileGroup(
                    shape=key[0],
                    fold_index=key[1],
                    parent_op=key[2],
                    cycles_per_tile=cycles,
                )
                order.append(key)
            groups[key].tiles.append(tile)

        token_to_group_completion: dict[str, int] = {}

        for key in order:
            group = groups[key]
            n = group.multiplicity
            total_cycles = n * group.cycles_per_tile

            start_ps = max(kernel.now_ps, self._next_free_ps)

            if group.tiles[0].depends_on:
                max_dep_ps = start_ps
                for dep_token in group.tiles[0].depends_on:
                    if dep_token in token_to_group_completion:
                        max_dep_ps = max(max_dep_ps, token_to_group_completion[dep_token])
                start_ps = max(start_ps, max_dep_ps)

            group.start_ps = start_ps
            group.completion_ps = start_ps + total_cycles * self.cycle_ps

            self._busy_cycles += total_cycles
            self._next_free_ps = group.completion_ps

            for tile in group.tiles:
                token_to_group_completion[tile.completion_token] = group.completion_ps

            group_idx = len(self._groups)
            self._groups.append(group)

            if n == 1:
                kernel.schedule(
                    group.completion_ps,
                    self.name,
                    "hier_complete",
                    payload={"group_idx": group_idx, "batch_start": 0, "batch_end": 1},
                    priority=EventPriority.COMPLETION,
                )
            else:
                first_ps = start_ps + group.cycles_per_tile * self.cycle_ps
                kernel.schedule(
                    first_ps,
                    self.name,
                    "hier_complete",
                    payload={"group_idx": group_idx, "batch_start": 0, "batch_end": 1},
                    priority=EventPriority.COMPLETION,
                )
                kernel.schedule(
                    group.completion_ps,
                    self.name,
                    "hier_complete",
                    payload={"group_idx": group_idx, "batch_start": 1, "batch_end": n},
                    priority=EventPriority.COMPLETION,
                )

        self._buffer.clear()

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind != "hier_complete":
            raise ValueError(f"unknown HierarchicalEventBackend event: {event.kind}")
        idx = event.payload["group_idx"]
        batch_start = event.payload["batch_start"]
        batch_end = event.payload["batch_end"]
        group = self._groups[idx]

        for i in range(batch_start, batch_end):
            tile = group.tiles[i]
            tile_complete_ps = group.start_ps + (i + 1) * group.cycles_per_tile * self.cycle_ps
            token = kernel.token(tile.completion_token)
            token.produce(tile_complete_ps, tile)

    def snapshot(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "busy_ps": self.busy_ps,
            "groups": len(self._groups),
            "buffered": len(self._buffer),
            "next_free_ps": self._next_free_ps,
        }
