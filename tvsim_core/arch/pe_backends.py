"""Unified PE-backend interface with event-driven, SCALE-Sim v2, and analytical implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from tvsim_core.lowering.gemm import GemmTile
from tvsim_core.engine.event import Accepted, EventPriority


class PEBackend(Protocol):
    """Compute backend that turns a ``GemmTile`` into a completion token."""

    name: str

    @property
    def busy_ps(self) -> int:
        """Accumulated PE busy time across all accepted tiles."""

    def try_accept(self, tile: GemmTile, now_ps: int, kernel: Any) -> Accepted:
        """Schedule the tile and return its completion token."""

    def register(self, kernel: Any) -> None:
        """Register any event-producing components with the kernel."""


class EventDrivenPEBackend:
    """Default tile-level event-driven PE array with full backpressure."""

    def __init__(
        self,
        rows: int = 64,
        cols: int = 64,
        cycle_ps: int = 1_000,
        issue_queue_depth: int = 2,
        completion_queue_depth: int = 2,
        name: str = "pe_array",
        body_cycle_multiplier: float = 1.0,
        element_bytes: int = 2,
        retain_history: bool = True,
        instances: int = 1,
    ) -> None:
        from tvsim_core.arch.pe_array import PEArray

        if instances <= 0:
            raise ValueError("instances must be positive")
        self.name = name
        self.cycle_ps = cycle_ps
        self.instances = instances
        self.arrays = [
            PEArray(
                name=f"{name}_a{i}" if instances > 1 else name,
                rows=rows,
                cols=cols,
                cycle_ps=cycle_ps,
                issue_queue_depth=issue_queue_depth,
                completion_queue_depth=completion_queue_depth,
                body_cycle_multiplier=body_cycle_multiplier,
                element_bytes=element_bytes,
                retain_history=retain_history,
            )
            for i in range(instances)
        ]
        # Preserve the single-array ``.pe`` surface for existing users.
        self.pe = self.arrays[0]
        self._next_array = 0

    @property
    def busy_ps(self) -> int:
        return sum(array.busy_cycles for array in self.arrays) * self.cycle_ps

    @property
    def local_sram_read_bytes(self) -> int:
        return sum(array.local_sram_read_bytes for array in self.arrays)

    @property
    def local_sram_write_bytes(self) -> int:
        return sum(array.local_sram_write_bytes for array in self.arrays)

    @property
    def rf_read_bytes(self) -> int:
        return sum(array.rf_read_bytes for array in self.arrays)

    @property
    def rf_write_bytes(self) -> int:
        return sum(array.rf_write_bytes for array in self.arrays)

    def try_accept(self, tile: GemmTile, now_ps: int, kernel: Any) -> Accepted:
        array = self.arrays[self._next_array]
        self._next_array = (self._next_array + 1) % self.instances
        return array.try_accept(tile, now_ps, kernel)

    def on_event(self, event: Any, kernel: Any) -> None:
        self.pe.on_event(event, kernel)

    def register(self, kernel: Any) -> None:
        for array in self.arrays:
            kernel.register(array)

    def snapshot(self) -> dict[str, Any]:
        if self.instances == 1:
            return self.pe.snapshot()
        return {"name": self.name, "instances": self.instances,
                "arrays": [array.snapshot() for array in self.arrays]}


class AnalyticalBackend:
    """Fast analytical backend that schedules a tile completion without event-level contention."""

    def __init__(self, cycle_ps: int = 1_000, name: str = "analytical_pe") -> None:
        self.name = name
        self.cycle_ps = cycle_ps
        self._busy_cycles = 0

    @property
    def busy_ps(self) -> int:
        return self._busy_cycles * self.cycle_ps

    def try_accept(self, tile: GemmTile, now_ps: int, kernel: Any) -> Accepted:
        cycles = tile.total_cycles
        self._busy_cycles += cycles
        complete_ps = now_ps + cycles * self.cycle_ps
        kernel.schedule(
            complete_ps,
            self.name,
            "analytical_complete",
            payload={"token": tile.completion_token},
            priority=EventPriority.COMPLETION,
        )
        return Accepted(tile.completion_token)

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind == "analytical_complete":
            kernel.produce_token(event.payload["token"])
        else:
            raise ValueError(f"unknown AnalyticalBackend event: {event.kind}")

    def register(self, kernel: Any) -> None:
        kernel.register(self)

    def snapshot(self) -> dict[str, Any]:
        return {"name": self.name, "busy_cycles": self._busy_cycles}


@dataclass(frozen=True)
class ScaleSimConfig:
    array_h: int = 16
    array_w: int = 16
    dataflow: str = "os"
    sram_kb: int = 1024
    bandwidth: int = 100


class ScaleSimBackend:
    """Use SCALE-Sim v2 to provide per-tile cycles while TVSim controls scheduling."""

    def __init__(
        self,
        config: ScaleSimConfig | None = None,
        cycle_ps: int = 1_000,
        name: str = "scalesim_pe",
    ) -> None:
        self.name = name
        self.config = config or ScaleSimConfig()
        self.cycle_ps = cycle_ps
        self._cache: dict[tuple[int, int, int], int] = {}
        self._busy_cycles = 0

    @property
    def busy_ps(self) -> int:
        return self._busy_cycles * self.cycle_ps

    def _cycles(self, tile: GemmTile) -> int:
        key = (tile.m_size, tile.n_size, tile.k_size)
        if key not in self._cache:
            from model_validation.runners.tvsim1_wan.scalesim_adapter import run_scalesim_direct

            self._cache[key] = run_scalesim_direct(
                tile.m_size,
                tile.n_size,
                tile.k_size,
                self.config.array_h,
                self.config.array_w,
                dataflow=self.config.dataflow,
                sram_kb=self.config.sram_kb,
                bandwidth=self.config.bandwidth,
            )
        return self._cache[key]

    def try_accept(self, tile: GemmTile, now_ps: int, kernel: Any) -> Accepted:
        cycles = self._cycles(tile)
        self._busy_cycles += cycles
        complete_ps = now_ps + cycles * self.cycle_ps
        kernel.schedule(
            complete_ps,
            self.name,
            "scalesim_complete",
            payload={"token": tile.completion_token},
            priority=EventPriority.COMPLETION,
        )
        return Accepted(tile.completion_token)

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind == "scalesim_complete":
            kernel.produce_token(event.payload["token"])
        else:
            raise ValueError(f"unknown ScaleSimBackend event: {event.kind}")

    def register(self, kernel: Any) -> None:
        kernel.register(self)

    def snapshot(self) -> dict[str, Any]:
        return {"name": self.name, "busy_cycles": self._busy_cycles}


def make_pe_backend(
    backend: str,
    *,
    rows: int = 64,
    cols: int = 64,
    cycle_ps: int = 1_000,
    issue_queue_depth: int = 2,
    completion_queue_depth: int = 2,
    scalesim_config: ScaleSimConfig | None = None,
    name: str | None = None,
    body_cycle_multiplier: float = 1.0,
    element_bytes: int = 2,
) -> PEBackend:
    """Factory for the supported PE backends."""

    mode = backend.strip().lower()
    if mode == "event_driven":
        return EventDrivenPEBackend(
            rows=rows,
            cols=cols,
            cycle_ps=cycle_ps,
            issue_queue_depth=issue_queue_depth,
            completion_queue_depth=completion_queue_depth,
            name=name or "pe_array",
            body_cycle_multiplier=body_cycle_multiplier,
            element_bytes=element_bytes,
        )
    if mode == "analytical":
        return AnalyticalBackend(cycle_ps=cycle_ps)
    if mode == "scalesim":
        return ScaleSimBackend(config=scalesim_config, cycle_ps=cycle_ps)
    if mode == "hierarchical":
        from tvsim_core.arch.hierarchical_backend import HierarchicalEventBackend

        return HierarchicalEventBackend(
            rows=rows,
            cols=cols,
            cycle_ps=cycle_ps,
            issue_queue_depth=issue_queue_depth,
            completion_queue_depth=completion_queue_depth,
        )
    raise ValueError(f"unsupported PE backend: {backend}")
