"""Replayable trace records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class TraceRecord:
    """One record in the deterministic simulation trace."""

    sequence: int
    time_ps: int
    target: str
    kind: str
    payload: Any


class TraceWriter:
    """Collects trace records during a simulation run."""

    def __init__(self) -> None:
        self.records: list[TraceRecord] = []

    def append(self, record: TraceRecord) -> None:
        self.records.append(record)

    def jsonl(self) -> str:
        """Return the trace as newline-delimited JSON."""
        lines = []
        for record in self.records:
            payload = record.payload
            if not isinstance(payload, (dict, list, str, int, float, bool, type(None))):
                payload = repr(payload)
            lines.append(
                json.dumps(
                    {
                        "sequence": record.sequence,
                        "time_ps": record.time_ps,
                        "target": record.target,
                        "kind": record.kind,
                        "payload": payload,
                    },
                    sort_keys=True,
                )
            )
        return "\n".join(lines) + ("\n" if lines else "")

    def digest(self) -> str:
        """Return a deterministic SHA-256 digest of the trace."""
        return hashlib.sha256(self.jsonl().encode("utf-8")).hexdigest()

    def snapshot(self) -> dict[str, Any]:
        return {"record_count": len(self.records)}
