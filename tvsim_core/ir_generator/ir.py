"""Versioned, resource-independent workload intermediate representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Any, Mapping


SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0"})


def _frozen_map(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True)
class TensorIR:
    tensor_id: str
    shape: tuple[int, ...]
    dtype: str
    layout: str = "row_major"
    storage_class: str = "unplaced"
    producer: str | None = None
    consumers: tuple[str, ...] = ()
    version: int = 0

    def __post_init__(self) -> None:
        if not self.tensor_id:
            raise ValueError("tensor_id must be non-empty")
        if not self.shape or any(dim <= 0 for dim in self.shape):
            raise ValueError(f"invalid tensor shape for {self.tensor_id}: {self.shape}")
        if self.version < 0:
            raise ValueError("tensor version must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_id": self.tensor_id,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "layout": self.layout,
            "storage_class": self.storage_class,
            "producer": self.producer,
            "consumers": list(self.consumers),
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TensorIR:
        return cls(
            tensor_id=str(data["tensor_id"]),
            shape=tuple(int(d) for d in data["shape"]),
            dtype=str(data["dtype"]),
            layout=str(data.get("layout", "row_major")),
            storage_class=str(data.get("storage_class", "unplaced")),
            producer=data.get("producer"),
            consumers=tuple(str(c) for c in data.get("consumers", ())),
            version=int(data.get("version", 0)),
        )


@dataclass(frozen=True)
class OpIR:
    op_id: str
    kind: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    data_deps: tuple[str, ...] = ()
    control_deps: tuple[str, ...] = ()
    attrs: Mapping[str, Any] = field(default_factory=dict)
    step: int | None = None
    branch: int | None = None

    def __post_init__(self) -> None:
        if not self.op_id or not self.kind:
            raise ValueError("op_id and kind must be non-empty")
        object.__setattr__(self, "attrs", _frozen_map(self.attrs))

    @property
    def deps(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.data_deps, *self.control_deps)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "kind": self.kind,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "data_deps": list(self.data_deps),
            "control_deps": list(self.control_deps),
            "attrs": dict(self.attrs),
            "step": self.step,
            "branch": self.branch,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OpIR:
        return cls(
            op_id=str(data["op_id"]),
            kind=str(data["kind"]),
            inputs=tuple(str(i) for i in data.get("inputs", ())),
            outputs=tuple(str(o) for o in data.get("outputs", ())),
            data_deps=tuple(str(d) for d in data.get("data_deps", ())),
            control_deps=tuple(str(d) for d in data.get("control_deps", ())),
            attrs=dict(data.get("attrs", {})),
            step=data.get("step"),
            branch=data.get("branch"),
        )


@dataclass(frozen=True)
class WorkloadIR:
    schema_version: str
    tensors: tuple[TensorIR, ...]
    ops: tuple[OpIR, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"unsupported schema_version {self.schema_version!r}; "
                f"supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )
        object.__setattr__(self, "metadata", _frozen_map(self.metadata))
        self.validate()

    def validate(self) -> None:
        tensor_ids = [tensor.tensor_id for tensor in self.tensors]
        op_ids = [op.op_id for op in self.ops]
        if len(tensor_ids) != len(set(tensor_ids)):
            raise ValueError("duplicate tensor identifiers")
        if len(op_ids) != len(set(op_ids)):
            raise ValueError("duplicate operation identifiers")

        tensors = set(tensor_ids)
        ops = set(op_ids)
        for op in self.ops:
            missing_tensors = (set(op.inputs) | set(op.outputs)) - tensors
            if missing_tensors:
                raise ValueError(f"{op.op_id} references missing tensors: {missing_tensors}")
            missing_deps = set(op.deps) - ops
            if missing_deps:
                raise ValueError(f"{op.op_id} references missing deps: {missing_deps}")
            if op.op_id in op.deps:
                raise ValueError(f"{op.op_id} depends on itself")
        self.topological_order()

    def topological_order(self) -> tuple[str, ...]:
        indegree = {op.op_id: len(op.deps) for op in self.ops}
        children: dict[str, list[str]] = {op.op_id: [] for op in self.ops}
        for op in self.ops:
            for dep in op.deps:
                children[dep].append(op.op_id)
        ready = sorted(op_id for op_id, degree in indegree.items() if degree == 0)
        order: list[str] = []
        while ready:
            op_id = ready.pop(0)
            order.append(op_id)
            for child in sorted(children[op_id]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                    ready.sort()
        if len(order) != len(self.ops):
            raise ValueError("operation dependency graph contains a cycle")
        return tuple(order)

    def digest(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "tensors": [tensor.__dict__ for tensor in self.tensors],
            "ops": [
                {
                    **{key: value for key, value in op.__dict__.items() if key != "attrs"},
                    "attrs": dict(op.attrs),
                }
                for op in self.ops
            ],
            "metadata": dict(self.metadata),
        }
        return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tensors": [tensor.to_dict() for tensor in self.tensors],
            "ops": [op.to_dict() for op in self.ops],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkloadIR:
        return cls(
            schema_version=str(data["schema_version"]),
            tensors=tuple(TensorIR.from_dict(t) for t in data["tensors"]),
            ops=tuple(OpIR.from_dict(o) for o in data["ops"]),
            metadata=dict(data.get("metadata", {})),
        )
