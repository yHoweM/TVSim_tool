"""Per-core scratchpad staging array (PD-separated data path, stage P-C).

Replaces the shared global-SRAM staging level on the PD path: every op's
input/output staging request is split into ``num_ports`` equal contiguous
shares, one per core's scratchpad port (round-robin would hide hot spots;
deterministic share i -> port i keeps the mapping auditable).  Each port
is a bandwidth+latency GlobalSRAM instance at the profile's P-scratchpad
caliber (512 GB/s R/W, 307 ps — the D scratchpad is the same macro).
Capacity is audited, not enforced (same convention as GlobalSRAM: staging
is modeled as a flow; tiled-residency scheduling is future work).

Byte accounting is unchanged: the dispatcher records the logical request;
this wrapper only fans the timing out across ports.
"""

from __future__ import annotations

from typing import Any

from tvsim_core.memory.global_sram import GlobalSRAM
from tvsim_core.memory.interface import (
    MemoryPort,
    MemoryRequest,
    MemorySpace,
    accepted_token,
    complete_request,
)


class ScratchpadArray:
    """N per-core scratchpad ports behind one MemoryPort interface.

    Two modes:
    - ``try_accept``: symmetric split of a staging request across all ports
      (activation staging — the array abstraction documented at P-C);
    - staged weight chains (stage P-C', TASA P-core semantics): the caller
      issues the DRAM read with ``completion_target`` = this array and
      ``completion_kind = "weight_sp_write"``; on completion the share is
      written to the designated port, then read back, and only the final
      SP-read completion produces the compute-gating token.  Weight shares
      are port-DIRECTED (share i -> port i: core i's weights stage in core
      i's own P scratchpad), unlike the symmetric activation split.
    """

    def __init__(
        self,
        name: str,
        *,
        num_ports: int,
        port_capacity_bytes: int,
        port_bandwidth_gbs: float,
        port_latency_ps: int,
        port_max_outstanding: int,
    ) -> None:
        if num_ports <= 0:
            raise ValueError("num_ports must be positive")
        self.name = name
        self.num_ports = num_ports
        self.ports = [
            GlobalSRAM(
                name=f"{name}.port{i}",
                capacity_bytes=port_capacity_bytes,
                bandwidth_bytes_per_ps=port_bandwidth_gbs / 1e3,
                read_latency_ps=port_latency_ps,
                write_latency_ps=port_latency_ps,
                max_outstanding=port_max_outstanding,
            )
            for i in range(num_ports)
        ]
        self._pending: dict[str, tuple[MemoryRequest, int]] = {}
        # Staged weight-chain bookkeeping: chain token -> remaining phases.
        self._staged: dict[str, dict[str, Any]] = {}
        self.staged_write_bytes = 0
        self.staged_read_bytes = 0

    @property
    def busy_ps(self) -> int:
        return sum(port.busy_ps for port in self.ports)

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        shares = self._split(request)
        self._pending[request.token(self.name)] = (request, len(shares))
        for index, share in enumerate(shares):
            self.ports[index].try_accept(share, now_ps, kernel)
        return accepted_token(request, self.name)

    def _split(self, request: MemoryRequest) -> list[MemoryRequest]:
        base, rem = divmod(request.size_bytes, self.num_ports)
        shares: list[MemoryRequest] = []
        for index in range(self.num_ports):
            size = base + (1 if index < rem else 0)
            if size <= 0:
                continue
            shares.append(
                MemoryRequest(
                    request_id=f"{request.request_id}.sp{index}",
                    address=index * base,
                    size_bytes=size,
                    is_write=request.is_write,
                    completion_token=f"{request.token(self.name)}.sp{index}",
                    completion_target=self.name,
                    completion_kind="scratchpad_share_complete",
                    completion_payload=request.token(self.name),
                    produce_completion_token=False,
                    memory_space=request.memory_space,
                )
            )
        return shares

    def on_event(self, event: Any, kernel: Any) -> None:
        kind = getattr(event, "kind", None)
        if kind == "scratchpad_share_complete":
            # complete_request wraps payloads in MemoryCompletion; the share's
            # completion_payload carries the original request's token.
            token = event.payload.request.completion_payload
            request, remaining = self._pending[token]
            remaining -= 1
            if remaining:
                self._pending[token] = (request, remaining)
            else:
                self._pending.pop(token)
                complete_request(kernel, self.name, request)
            return
        if kind in ("weight_sp_write", "weight_sp_read"):
            self._on_staged(event, kernel, write=(kind == "weight_sp_write"))
            return
        raise ValueError(f"{self.name}: unknown event {event.kind}")

    # ------------------------------------------------------------------
    # Staged weight chain (TASA P-core semantics, stage P-C')
    # ------------------------------------------------------------------

    def staged_chain_request(self, final_token: str, port_index: int,
                             size_bytes: int) -> None:
        """Register a weight staging chain before its DRAM read completes.

        The dispatcher issues the DRAM read with completion_kind
        ``weight_sp_write`` targeting this array; the chain state lives
        here so the write/read phases can be re-issued event-side.
        """
        self._staged[final_token] = {
            "port": port_index,
            "bytes": size_bytes,
            "phase": "await_dram",
        }

    def _on_staged(self, event: Any, kernel: Any, *, write: bool) -> None:
        sub = event.payload.request  # MemoryCompletion.request
        final_token = sub.completion_payload
        state = self._staged.get(final_token)
        if state is None:
            raise RuntimeError(f"{self.name}: staged chain {final_token} unknown")
        port = self.ports[state["port"]]
        size = state["bytes"]
        if write:
            state["phase"] = "sp_read"
            self.staged_write_bytes += size
            phase_req = MemoryRequest(
                request_id=f"{sub.request_id}.spw",
                address=0,
                size_bytes=size,
                is_write=True,
                completion_token=f"{final_token}.spw",
                completion_target=self.name,
                completion_kind="weight_sp_read",
                completion_payload=final_token,
                produce_completion_token=False,
                memory_space=MemorySpace.CORE_SCRATCHPAD,
            )
        else:
            state["phase"] = "done"
            self.staged_read_bytes += size
            phase_req = MemoryRequest(
                request_id=f"{sub.request_id}.spr",
                address=0,
                size_bytes=size,
                is_write=False,
                completion_token=final_token,
                completion_target=None,
                produce_completion_token=True,
                memory_space=MemorySpace.CORE_SCRATCHPAD,
            )
        port.try_accept(phase_req, kernel.now_ps, kernel)
        if state["phase"] == "done":
            self._staged.pop(final_token)

    def register_backends(self, kernel: Any) -> None:
        for port in self.ports:
            kernel.register(port)

    def snapshot(self) -> dict[str, Any]:
        return {
            "num_ports": self.num_ports,
            "outstanding": len(self._pending),
            "staged_weight_write_bytes": self.staged_write_bytes,
            "staged_weight_read_bytes": self.staged_read_bytes,
            "ports": [port.snapshot() for port in self.ports],
        }
