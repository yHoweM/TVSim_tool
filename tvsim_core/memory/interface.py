"""Common contracts for cycle-level memory components."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from tvsim_core.engine.event import AcceptResult, Accepted, EventPriority


class MemorySpace(str, Enum):
    """Architecturally visible memory spaces.

    ``GLOBAL_SRAM`` is the on-chip scratchpad that stages operands/results
    between off-chip memory and the compute units. ``DRAM3D`` is the
    hybrid-bonded 3D-DRAM stack of the LLM-serving platform.
    """

    HB_WMEM = "HB-WMEM"
    LPDDR5 = "LPDDR5"
    GLOBAL_SRAM = "GLOBAL_SRAM"
    DRAM3D = "3D-DRAM"
    # PD-separated data path (stage P-C): per-core scratchpad staging ports;
    # homogeneous profiles never use this space.
    CORE_SCRATCHPAD = "CORE_SCRATCHPAD"
    # PD path (stage P-F): on-chip mesh NoC (x distribution / partial-sum
    # reduction) and the per-core P<->D dedicated links.
    NOC = "NOC"
    PD_LINK = "PD_LINK"


class TrafficClass(str, Enum):
    """Semantic traffic classes used for auditable byte accounting."""

    STATIC_WEIGHT = "static_weight"
    ACTIVATION = "activation"
    OUTPUT = "output"
    CACHE = "cache"


@dataclass(frozen=True, slots=True)
class MemoryTransfer:
    """A semantic transfer before addresses and DMA bursts are assigned."""

    memory_space: MemorySpace
    traffic_class: TrafficClass
    size_bytes: int
    is_write: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "memory_space", MemorySpace(self.memory_space))
        object.__setattr__(self, "traffic_class", TrafficClass(self.traffic_class))
        if self.size_bytes <= 0:
            raise ValueError("size_bytes must be positive")


@dataclass(frozen=True, slots=True)
class MemoryRequest:
    """A byte-addressed memory transaction.

    ``completion_target`` is optional. Public requests produce a completion
    token and may additionally notify a target. Internal wrapper requests can
    set ``produce_completion_token=False`` when the target event is the sole
    completion path, avoiding an unconsumed token per DMA/NoC sub-request.
    """

    request_id: str
    address: int
    size_bytes: int
    is_write: bool = False
    completion_token: str | None = None
    completion_target: str | None = None
    completion_kind: str = "memory_complete"
    completion_payload: Any = field(default=None, compare=False, repr=False)
    produce_completion_token: bool = True
    memory_space: MemorySpace = MemorySpace.LPDDR5

    def __post_init__(self) -> None:
        # Fast path: Enum(x) on an existing member costs a full Enum.__call__
        # per request, which dominates at O(10^5) transactions per layer-step.
        if type(self.memory_space) is not MemorySpace:
            object.__setattr__(self, "memory_space", MemorySpace(self.memory_space))
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if self.address < 0:
            raise ValueError("address must be non-negative")
        if self.size_bytes <= 0:
            raise ValueError("size_bytes must be positive")

    def token(self, owner: str) -> str:
        return self.completion_token or f"{owner}:{self.request_id}"


@dataclass(frozen=True, slots=True)
class MemoryCompletion:
    request: MemoryRequest
    payload: Any = None


class MemoryPort(Protocol):
    name: str

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any) -> AcceptResult:
        """Accept the whole request atomically, or return ``Retry``."""


def complete_request(
    kernel: Any,
    owner: str,
    request: MemoryRequest,
    payload: Any = None,
    *,
    delay_ps: int = 0,
) -> str:
    """Produce a request token and optionally notify its upstream component."""

    if delay_ps < 0:
        raise ValueError("delay_ps must be non-negative")
    token = request.token(owner)
    if delay_ps:
        raise ValueError("delayed completion must be scheduled by the component")
    if request.produce_completion_token:
        kernel.produce_token(token, payload)
    if request.completion_target is not None:
        kernel.schedule(
            kernel.now_ps,
            request.completion_target,
            request.completion_kind,
            MemoryCompletion(request, payload),
            priority=EventPriority.COMPLETION,
        )
    return token


def accepted_token(request: MemoryRequest, owner: str) -> Accepted:
    return Accepted(request.token(owner))
