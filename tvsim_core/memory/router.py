"""Route memory requests to the backend for their declared memory space."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tvsim_core.memory.interface import MemoryPort, MemoryRequest, MemorySpace


class MemoryRouter:
    """A strict router with distinct backends per memory space.

    All memory spaces referenced by callers must have a backend configured;
    the router no longer enforces a fixed set of spaces so that on-chip
    ``GLOBAL_SRAM`` can coexist with off-chip HB-WMEM and LPDDR5.
    """

    def __init__(
        self,
        backends: Mapping[MemorySpace | str, MemoryPort],
        *,
        name: str = "memory_router",
    ) -> None:
        self.name = name
        self.backends = {MemorySpace(space): backend for space, backend in backends.items()}
        if len({id(backend) for backend in self.backends.values()}) != len(self.backends):
            raise ValueError("each memory space must have a distinct backend")
        if not self.backends:
            raise ValueError("at least one memory backend is required")

    @property
    def busy_ps(self) -> int:
        return sum(backend.busy_ps for backend in self.backends.values())

    def backend_for(self, memory_space: MemorySpace | str) -> MemoryPort:
        return self.backends[MemorySpace(memory_space)]

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        return self.backend_for(request.memory_space).try_accept(request, now_ps, kernel)

    def register_backends(self, kernel: Any) -> None:
        """Register routed event-producing components with an event kernel."""

        for backend in self.backends.values():
            kernel.register(backend)
            if hasattr(backend, "register_backends"):
                backend.register_backends(kernel)

    def snapshot(self) -> dict[str, Any]:
        return {
            space.value: backend.snapshot()
            for space, backend in sorted(self.backends.items(), key=lambda item: item[0].value)
        }
