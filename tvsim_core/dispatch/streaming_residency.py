"""Capacity-bounded streaming of task operand regions into on-chip SRAM.

The semantic tensor address remains an off-chip address.  A region becomes
readable by a task only after its off-chip read and on-chip landing requests
complete.  Resident regions are pinned while consumers read them; unpinned
regions are retained for reuse and evicted on demand.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Any

from tvsim_core.engine.event import Accepted, EventPriority, Retry
from tvsim_core.memory.interface import MemoryRequest, MemorySpace


@dataclass(frozen=True, slots=True)
class RegionAccess:
    access_id: str
    tensor_id: str
    tensor_offset_bytes: int
    backing_address: int
    size_bytes: int
    memory_space: MemorySpace
    target: str
    core_index: int
    load_from_offchip: bool = True

    def __post_init__(self) -> None:
        if not self.access_id or not self.tensor_id:
            raise ValueError("region accesses require access and tensor ids")
        if self.tensor_offset_bytes < 0 or self.backing_address < 0:
            raise ValueError("region addresses must be non-negative")
        if self.size_bytes <= 0:
            raise ValueError("region size must be positive")
        if self.target not in {"global_sram", "weight_buffer"}:
            raise ValueError(f"unsupported residency target {self.target!r}")
        if self.core_index < 0:
            raise ValueError("core_index must be non-negative")

    @property
    def key(self) -> tuple[str, str, int, int, MemorySpace]:
        return (
            self.target,
            self.tensor_id,
            self.tensor_offset_bytes,
            self.size_bytes,
            self.memory_space,
        )


@dataclass(slots=True)
class _RegionEntry:
    key: tuple[str, str, int, int, MemorySpace]
    physical_address: int
    allocation_bytes: int
    size_bytes: int
    ready_token: str
    pin_count: int
    last_use: int
    ready: bool = False


class _ResidencyPool:
    def __init__(self, name: str, capacity_bytes: int, alignment_bytes: int) -> None:
        if capacity_bytes <= 0 or alignment_bytes <= 0:
            raise ValueError("residency capacity and alignment must be positive")
        self.name = name
        self.capacity_bytes = capacity_bytes
        self.alignment_bytes = alignment_bytes
        self.entries: dict[
            tuple[str, str, int, int, MemorySpace], _RegionEntry
        ] = {}
        self.free_segments: list[tuple[int, int]] = [(0, capacity_bytes)]
        self.wakeup_generation = 0
        self.wakeup_token = f"{name}.capacity_available.0"
        self.resident_bytes = 0
        self.peak_resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.load_misses = 0
        self.reserve_misses = 0
        self.evictions = 0
        self.capacity_stalls = 0
        self.retired_ready_tokens: list[str] = []
        # Lazy LRU heap of eviction candidates: (last_use, physical_address,
        # insertion sequence, key).  Pushed when a ready region is released to
        # pin_count == 0; stale entries (re-pinned, re-used, or discarded
        # regions) are skipped on pop.  This keeps _evict_one O(log n)
        # instead of scanning every resident region on each eviction, with
        # identical victim selection (min of last_use, then address).
        self._evict_heap: list[tuple[int, int, int, tuple]] = []
        self._evict_sequence = 0

    def _allocation_bytes(self, size_bytes: int) -> int:
        align = self.alignment_bytes
        return ((size_bytes + align - 1) // align) * align

    def _allocate_segment(self, size_bytes: int) -> int | None:
        for index, (address, available) in enumerate(self.free_segments):
            if available < size_bytes:
                continue
            if available == size_bytes:
                self.free_segments.pop(index)
            else:
                self.free_segments[index] = (address + size_bytes, available - size_bytes)
            return address
        return None

    def _free_segment(self, address: int, size_bytes: int) -> None:
        self.free_segments.append((address, size_bytes))
        self.free_segments.sort()
        merged: list[tuple[int, int]] = []
        for start, length in self.free_segments:
            if merged and merged[-1][0] + merged[-1][1] == start:
                previous_start, previous_length = merged[-1]
                merged[-1] = (previous_start, previous_length + length)
            else:
                merged.append((start, length))
        self.free_segments = merged

    def _note_evictable(self, entry: _RegionEntry) -> None:
        heapq.heappush(
            self._evict_heap,
            (entry.last_use, entry.physical_address, self._evict_sequence, entry.key),
        )
        self._evict_sequence += 1
        # Bound stale heap growth: rebuild from live candidates when the heap
        # is mostly garbage.  Amortized O(n) rebuilds stay rare because each
        # rebuild shrinks the heap to the live candidate set.
        if len(self._evict_heap) > 4 * max(16, len(self.entries)):
            self._evict_heap = [
                (entry.last_use, entry.physical_address, seq, entry.key)
                for seq, entry in enumerate(self.entries.values())
                if entry.ready and entry.pin_count == 0
            ]
            heapq.heapify(self._evict_heap)
            self._evict_sequence = len(self._evict_heap)

    def _evict_one(self) -> bool:
        while self._evict_heap:
            last_use, address, _seq, key = heapq.heappop(self._evict_heap)
            entry = self.entries.get(key)
            if (
                entry is None
                or not entry.ready
                or entry.pin_count != 0
                or entry.last_use != last_use
                or entry.physical_address != address
            ):
                continue  # stale heap entry
            victim = entry
            break
        else:
            return False
        del self.entries[victim.key]
        self.retired_ready_tokens.append(victim.ready_token)
        self._free_segment(victim.physical_address, victim.allocation_bytes)
        self.resident_bytes -= victim.allocation_bytes
        self.evictions += 1
        return True

    def acquire(
        self,
        access: RegionAccess,
        *,
        use_sequence: int,
        ready_token: str,
    ) -> tuple[_RegionEntry | None, bool]:
        entry = self.entries.get(access.key)
        if entry is not None:
            entry.pin_count += 1
            entry.last_use = use_sequence
            self.hits += 1
            return entry, False

        allocation_bytes = self._allocation_bytes(access.size_bytes)
        if allocation_bytes > self.capacity_bytes:
            raise ValueError(
                f"{self.name}: {access.tensor_id} region of {access.size_bytes} B "
                f"exceeds {self.capacity_bytes} B capacity"
            )
        address = self._allocate_segment(allocation_bytes)
        while address is None and self._evict_one():
            address = self._allocate_segment(allocation_bytes)
        if address is None:
            self.capacity_stalls += 1
            return None, False

        entry = _RegionEntry(
            key=access.key,
            physical_address=address,
            allocation_bytes=allocation_bytes,
            size_bytes=access.size_bytes,
            ready_token=ready_token,
            pin_count=1,
            last_use=use_sequence,
        )
        self.entries[access.key] = entry
        self.resident_bytes += allocation_bytes
        self.peak_resident_bytes = max(self.peak_resident_bytes, self.resident_bytes)
        self.misses += 1
        if access.load_from_offchip:
            self.load_misses += 1
        else:
            self.reserve_misses += 1
        return entry, True

    def release(
        self,
        key: tuple[str, str, int, int, MemorySpace],
        kernel: Any,
        *,
        discard: bool,
    ) -> None:
        entry = self.entries.get(key)
        if entry is None or entry.pin_count <= 0:
            raise RuntimeError(f"{self.name}: release of an unpinned region {key}")
        entry.pin_count -= 1
        if entry.pin_count:
            return
        if discard:
            del self.entries[key]
            self.retired_ready_tokens.append(entry.ready_token)
            self._free_segment(entry.physical_address, entry.allocation_bytes)
            self.resident_bytes -= entry.allocation_bytes
        elif entry.ready:
            self._note_evictable(entry)
        kernel.produce_ephemeral_token(self.wakeup_token)
        self.wakeup_generation += 1
        self.wakeup_token = f"{self.name}.capacity_available.{self.wakeup_generation}"

    def take_retired_ready_tokens(self) -> tuple[str, ...]:
        tokens = tuple(self.retired_ready_tokens)
        self.retired_ready_tokens.clear()
        return tokens

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "resident_bytes": self.resident_bytes,
            "peak_resident_bytes": self.peak_resident_bytes,
            "resident_regions": len(self.entries),
            "pinned_regions": sum(entry.pin_count > 0 for entry in self.entries.values()),
            "hits": self.hits,
            "misses": self.misses,
            "load_misses": self.load_misses,
            "reserve_misses": self.reserve_misses,
            "evictions": self.evictions,
            "capacity_stalls": self.capacity_stalls,
            "all_regions_in_bounds": all(
                entry.physical_address + entry.allocation_bytes <= self.capacity_bytes
                for entry in self.entries.values()
            ),
        }


class StreamingResidencyManager:
    """Event component for off-chip region fetch, landing, reuse, and eviction."""

    def __init__(
        self,
        *,
        name: str,
        memory_router: Any,
        resource_graph: Any,
        weight_buffer: Any | None,
        transaction_bytes: int,
    ) -> None:
        if transaction_bytes <= 0:
            raise ValueError("transaction_bytes must be positive")
        self.name = name
        self.memory_router = memory_router
        self.rg = resource_graph
        self.weight_buffer = weight_buffer
        self.transaction_bytes = transaction_bytes
        self._pools = {
            "global_sram": _ResidencyPool(
                f"{name}.global_sram",
                resource_graph.global_sram.capacity_bytes,
                transaction_bytes,
            )
        }
        if weight_buffer is not None:
            self._pools["weight_buffer"] = _ResidencyPool(
                f"{name}.weight_buffer",
                weight_buffer.capacity_bytes,
                transaction_bytes,
            )
        self._sequence = 0
        self._use_sequence = 0
        self._access_to_key: dict[
            str, tuple[str, str, int, int, MemorySpace]
        ] = {}
        self._pending_access: dict[
            tuple[str, str, int, int, MemorySpace], RegionAccess
        ] = {}
        self.offchip_read_bytes: dict[MemorySpace, int] = {
            MemorySpace.LPDDR5: 0,
            MemorySpace.HB_WMEM: 0,
        }

    def _pool(self, target: str) -> _ResidencyPool:
        try:
            return self._pools[target]
        except KeyError as error:
            raise ValueError(f"{self.name}: no physical pool for {target}") from error

    def try_accept(self, access: RegionAccess, now_ps: int, kernel: Any):
        del now_ps
        self._use_sequence += 1
        ready_token = f"{self.name}.region_ready.{self._sequence}"
        entry, created = self._pool(access.target).acquire(
            access,
            use_sequence=self._use_sequence,
            ready_token=ready_token,
        )
        for token in self._pool(access.target).take_retired_ready_tokens():
            kernel.retire_token(token)
        if entry is None:
            pool = self._pool(access.target)
            return Retry("residency-capacity-full", pool.wakeup_token, pool.name)

        self._access_to_key[access.access_id] = access.key
        if not created:
            return Accepted(entry.ready_token)

        self._sequence += 1
        if not access.load_from_offchip:
            entry.ready = True
            kernel.produce_token(entry.ready_token)
            return Accepted(entry.ready_token)
        self._pending_access[access.key] = access
        self.offchip_read_bytes[access.memory_space] = (
            self.offchip_read_bytes.get(access.memory_space, 0) + access.size_bytes
        )
        self._issue_offchip(access, kernel)
        return Accepted(entry.ready_token)

    def _memory_request(
        self,
        access: RegionAccess,
        stage: str,
        *,
        address: int,
        is_write: bool,
        memory_space: MemorySpace,
    ) -> MemoryRequest:
        token = f"{self.name}.{stage}.{self._sequence}.done"
        self._sequence += 1
        return MemoryRequest(
            request_id=f"{access.access_id}.{stage}.{self._sequence}",
            address=address,
            size_bytes=access.size_bytes,
            is_write=is_write,
            completion_token=token,
            memory_space=memory_space,
        )

    def _issue_or_retry(
        self,
        resource: Any,
        request: MemoryRequest,
        *,
        retry_kind: str,
        retry_payload: Any,
        completion_kind: str,
        completion_payload: Any,
        kernel: Any,
    ) -> None:
        result = resource.try_accept(request, kernel.now_ps, kernel)
        if isinstance(result, Retry):
            kernel.schedule_after_token(
                result.wakeup_token,
                self.name,
                retry_kind,
                retry_payload,
                priority=EventPriority.ISSUE,
            )
            return
        if not isinstance(result, Accepted):
            raise TypeError(f"{resource.name}: invalid acceptance result {result!r}")
        kernel.schedule_after_token(
            result.completion_token,
            self.name,
            completion_kind,
            completion_payload,
            priority=EventPriority.COMPLETION,
            consume=True,
        )

    def _issue_offchip(self, access: RegionAccess, kernel: Any) -> None:
        request = self._memory_request(
            access,
            "offchip_read",
            address=access.backing_address,
            is_write=False,
            memory_space=access.memory_space,
        )
        self._issue_or_retry(
            self.memory_router,
            request,
            retry_kind="retry_offchip",
            retry_payload=(access, request),
            completion_kind="offchip_done",
            completion_payload=access,
            kernel=kernel,
        )

    def _issue_landing(self, access: RegionAccess, kernel: Any) -> None:
        entry = self._pool(access.target).entries[access.key]
        if access.target == "weight_buffer":
            resource = self.weight_buffer
        else:
            resource = self.rg.system_dma_channels[access.core_index]
        request = self._memory_request(
            access,
            "onchip_landing",
            address=entry.physical_address,
            is_write=True,
            memory_space=(
                MemorySpace.HB_WMEM
                if access.target == "weight_buffer"
                else MemorySpace.GLOBAL_SRAM
            ),
        )
        self._issue_or_retry(
            resource,
            request,
            retry_kind="retry_landing",
            retry_payload=(access, resource, request),
            completion_kind="landing_done",
            completion_payload=access,
            kernel=kernel,
        )

    def physical_address(self, access: RegionAccess) -> int:
        entry = self._pool(access.target).entries.get(access.key)
        if entry is None or not entry.ready:
            raise RuntimeError(f"{self.name}: region {access.key} is not ready")
        return entry.physical_address

    def release(self, access: RegionAccess, kernel: Any, *, discard: bool = False) -> None:
        try:
            key = self._access_to_key.pop(access.access_id)
        except KeyError as error:
            raise RuntimeError(f"{self.name}: unknown access {access.access_id}") from error
        self._pool(access.target).release(key, kernel, discard=discard)
        for token in self._pool(access.target).take_retired_ready_tokens():
            kernel.retire_token(token)

    def on_event(self, event: Any, kernel: Any) -> None:
        if event.kind == "retry_offchip":
            access, request = event.payload
            self._issue_or_retry(
                self.memory_router,
                request,
                retry_kind="retry_offchip",
                retry_payload=(access, request),
                completion_kind="offchip_done",
                completion_payload=access,
                kernel=kernel,
            )
            return
        if event.kind == "offchip_done":
            self._issue_landing(event.payload, kernel)
            return
        if event.kind == "retry_landing":
            access, resource, request = event.payload
            self._issue_or_retry(
                resource,
                request,
                retry_kind="retry_landing",
                retry_payload=(access, resource, request),
                completion_kind="landing_done",
                completion_payload=access,
                kernel=kernel,
            )
            return
        if event.kind == "landing_done":
            access = event.payload
            entry = self._pool(access.target).entries[access.key]
            entry.ready = True
            self._pending_access.pop(access.key)
            kernel.produce_token(entry.ready_token)
            return
        raise ValueError(f"{self.name}: unknown event {event.kind}")

    def snapshot(self) -> dict[str, Any]:
        return {
            "transaction_bytes": self.transaction_bytes,
            "offchip_read_bytes": {
                space.value: size for space, size in self.offchip_read_bytes.items()
            },
            "pending_regions": len(self._pending_access),
            "pools": {name: pool.snapshot() for name, pool in self._pools.items()},
        }
