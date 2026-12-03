"""Pluggable Cache-DiT hit/miss decision providers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import math
from typing import Iterable, Mapping, Protocol


class Decision(str, Enum):
    HIT = "hit"
    MISS = "miss"


def _decision(value: Decision | str | bool) -> Decision:
    if isinstance(value, Decision):
        return value
    if isinstance(value, bool):
        return Decision.HIT if value else Decision.MISS
    normalized = value.lower()
    aliases = {"h": Decision.HIT, "hit": Decision.HIT, "m": Decision.MISS, "miss": Decision.MISS}
    try:
        return aliases[normalized]
    except KeyError as error:
        raise ValueError(f"invalid cache decision: {value!r}") from error


@dataclass(frozen=True)
class DecisionContext:
    step: int
    branch: int
    score: float | None = None

    def __post_init__(self) -> None:
        if self.step < 0 or self.branch < 0:
            raise ValueError("step and branch must be non-negative")
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("judge score must be finite")


class DecisionProvider(Protocol):
    def decide(self, context: DecisionContext) -> Decision:
        """Return a decision after the judge score has been produced."""


class ReplayDecisionProvider:
    """Replay decisions from either a step/branch map or an ordered trace."""

    def __init__(
        self,
        decisions: Mapping[tuple[int, int], Decision | str | bool]
        | Iterable[Decision | str | bool],
    ) -> None:
        self._by_key: dict[tuple[int, int], Decision] | None
        self._trace: tuple[Decision, ...] | None
        self._cursor = 0
        if isinstance(decisions, Mapping):
            self._by_key = {key: _decision(value) for key, value in decisions.items()}
            self._trace = None
        else:
            self._by_key = None
            self._trace = tuple(_decision(value) for value in decisions)

    def decide(self, context: DecisionContext) -> Decision:
        if self._by_key is not None:
            try:
                return self._by_key[(context.step, context.branch)]
            except KeyError as error:
                raise KeyError(
                    f"no replay decision for step={context.step}, branch={context.branch}"
                ) from error
        assert self._trace is not None
        if self._cursor >= len(self._trace):
            raise IndexError("replay decision trace exhausted")
        result = self._trace[self._cursor]
        self._cursor += 1
        return result


@dataclass(frozen=True)
class ThresholdDecisionProvider:
    threshold: float
    hit_when_equal: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold):
            raise ValueError("threshold must be finite")

    def decide(self, context: DecisionContext) -> Decision:
        if context.score is None:
            raise ValueError("threshold decisions require a judge score")
        hit = context.score <= self.threshold if self.hit_when_equal else context.score < self.threshold
        return Decision.HIT if hit else Decision.MISS


@dataclass(frozen=True)
class StatisticalDecisionProvider:
    """Order-independent Bernoulli provider, deterministic for seed/step/branch."""

    hit_probability: float
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.hit_probability <= 1.0:
            raise ValueError("hit_probability must be in [0, 1]")

    def decide(self, context: DecisionContext) -> Decision:
        payload = f"{self.seed}:{context.step}:{context.branch}".encode()
        sample = int.from_bytes(sha256(payload).digest()[:8], "big") / 2**64
        return Decision.HIT if sample < self.hit_probability else Decision.MISS
