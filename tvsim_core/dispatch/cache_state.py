"""Transactional, CFG-branch-local Cache-DiT state storage."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


CACHE_TENSORS = ("Fn", "Mn", "RMn")


@dataclass(frozen=True)
class CacheTensorRef:
    """Physical allocation committed as one Cache-DiT tensor version."""

    tensor: str
    address: int
    size_bytes: int
    dtype: str = "bf16"
    memory_space: str = "LPDDR5"

    def __post_init__(self) -> None:
        if self.tensor not in CACHE_TENSORS:
            raise ValueError(f"unknown Cache-DiT tensor {self.tensor}")
        if self.address < 0 or self.size_bytes <= 0:
            raise ValueError("cache tensor address/size is invalid")


class CacheStateError(RuntimeError):
    """Base error for invalid cache-state access."""


class UncommittedStateError(CacheStateError):
    """Raised when code attempts to expose a staged value."""


class StaleTransactionError(CacheStateError):
    """Raised when another transaction changed a branch before commit."""


@dataclass(frozen=True)
class VersionedState:
    value: Any
    version: int


class CacheState:
    """Committed Cache-DiT state.

    Each CFG branch owns independent Fn/Mn/RMn versions. Writes are invisible
    until the transaction commits atomically.
    """

    def __init__(self) -> None:
        self._committed: dict[int, dict[str, VersionedState]] = {}

    @staticmethod
    def _check_branch(branch: int) -> None:
        if branch < 0:
            raise ValueError("branch must be non-negative")

    @staticmethod
    def _check_name(name: str) -> None:
        if name not in CACHE_TENSORS:
            raise KeyError(f"unknown Cache-DiT tensor: {name}")

    def begin(self, branch: int) -> "CacheTransaction":
        self._check_branch(branch)
        base = {name: state.version for name, state in self._committed.get(branch, {}).items()}
        return CacheTransaction(self, branch, base)

    def contains(self, branch: int, name: str | None = None) -> bool:
        self._check_branch(branch)
        if name is not None:
            self._check_name(name)
            return name in self._committed.get(branch, {})
        return all(item in self._committed.get(branch, {}) for item in CACHE_TENSORS)

    def read(self, branch: int, name: str) -> VersionedState:
        self._check_branch(branch)
        self._check_name(name)
        try:
            return self._committed[branch][name]
        except KeyError as error:
            raise KeyError(f"no committed {name} for branch {branch}") from error

    def versions(self, branch: int) -> Mapping[str, int]:
        self._check_branch(branch)
        return MappingProxyType(
            {name: state.version for name, state in self._committed.get(branch, {}).items()}
        )

    def snapshot(self) -> dict[int, dict[str, dict[str, Any]]]:
        return {
            branch: {
                name: {
                    "version": state.version,
                    "value": (
                        state.value.__dict__
                        if isinstance(state.value, CacheTensorRef)
                        else state.value
                    ),
                }
                for name, state in sorted(states.items())
            }
            for branch, states in sorted(self._committed.items())
        }

    def _commit(
        self, branch: int, base_versions: Mapping[str, int], staged: Mapping[str, Any]
    ) -> Mapping[str, VersionedState]:
        current = self._committed.get(branch, {})
        if {name: state.version for name, state in current.items()} != dict(base_versions):
            raise StaleTransactionError(f"branch {branch} changed before commit")
        updated = dict(current)
        committed: dict[str, VersionedState] = {}
        for name, value in staged.items():
            version = current[name].version + 1 if name in current else 0
            committed[name] = VersionedState(value, version)
            updated[name] = committed[name]
        self._committed[branch] = updated
        return MappingProxyType(committed)


class CacheTransaction:
    def __init__(
        self, owner: CacheState, branch: int, base_versions: Mapping[str, int]
    ) -> None:
        self._owner = owner
        self.branch = branch
        self._base_versions = dict(base_versions)
        self._staged: dict[str, Any] = {}
        self._closed = False

    def stage(self, name: str, value: Any) -> None:
        if self._closed:
            raise CacheStateError("transaction is closed")
        self._owner._check_name(name)
        self._staged[name] = value

    def stage_all(self, *, Fn: Any, Mn: Any, RMn: Any) -> None:
        self.stage("Fn", Fn)
        self.stage("Mn", Mn)
        self.stage("RMn", RMn)

    def read(self, name: str) -> VersionedState:
        self._owner._check_name(name)
        if name in self._staged:
            raise UncommittedStateError(f"{name} is staged but not committed")
        return self._owner.read(self.branch, name)

    def commit(self) -> Mapping[str, VersionedState]:
        if self._closed:
            raise CacheStateError("transaction is closed")
        result = self._owner._commit(self.branch, self._base_versions, self._staged)
        self._closed = True
        return result

    def abort(self) -> None:
        self._staged.clear()
        self._closed = True
