"""Dynamic Cache-DiT control flow with judge-before-path semantics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from .cache_state import CACHE_TENSORS, CacheState, CacheTensorRef
from .decision import Decision, DecisionContext, DecisionProvider


class CachePath(str, Enum):
    WARMUP = "warmup"
    HIT = "hit"
    MISS = "miss"
    FORCED_MISS = "forced_miss"


@dataclass(frozen=True)
class CacheDiTConfig:
    warmup_steps: int
    fn_blocks: int
    total_blocks: int
    max_continuous_hits: int | None = None

    def __post_init__(self) -> None:
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if not 0 < self.fn_blocks <= self.total_blocks:
            raise ValueError("fn_blocks must be in [1, total_blocks]")
        if self.max_continuous_hits is not None and self.max_continuous_hits < 0:
            raise ValueError("max_continuous_hits must be non-negative or None")


@dataclass(frozen=True)
class CacheExecution:
    step: int
    branch: int
    path: CachePath
    actions: tuple[str, ...]
    provider_decision: Decision | None = None
    forced_reason: str | None = None


@dataclass(frozen=True)
class CacheTraffic:
    action: str
    tensor: str
    address: int
    size_bytes: int
    is_write: bool
    memory_space: str


class PendingJudge:
    """A prefix that has executed but has not selected its dynamic suffix."""

    def __init__(self, runtime: "CacheDiTRuntime", step: int, branch: int) -> None:
        self._runtime = runtime
        self.step = step
        self.branch = branch
        self.actions = ("load_Fn", "load_Mn", "run_Fn_blocks", "judge")
        self._resolved = False

    def resolve(
        self, score: float | None, new_state: Mapping[str, Any] | None = None
    ) -> CacheExecution:
        if self._resolved:
            raise RuntimeError("judge has already been resolved")
        self._resolved = True
        return self._runtime._resolve(self.step, self.branch, score, new_state)


class CacheDiTRuntime:
    def __init__(
        self,
        config: CacheDiTConfig,
        decisions: DecisionProvider,
        state: CacheState | None = None,
    ) -> None:
        self.config = config
        self.decisions = decisions
        self.state = state if state is not None else CacheState()
        self._hit_streak: dict[int, int] = {}

    @staticmethod
    def _validate_position(step: int, branch: int) -> None:
        if step < 0 or branch < 0:
            raise ValueError("step and branch must be non-negative")

    @staticmethod
    def _require_state(values: Mapping[str, Any] | None) -> Mapping[str, Any]:
        if values is None or set(values) != set(CACHE_TENSORS):
            raise ValueError("warmup/miss must provide exactly Fn, Mn, and RMn")
        return values

    def execute_warmup(
        self, step: int, branch: int, new_state: Mapping[str, Any]
    ) -> CacheExecution:
        self._validate_position(step, branch)
        if step >= self.config.warmup_steps:
            raise ValueError("step is outside the warmup window")
        values = self._require_state(new_state)
        transaction = self.state.begin(branch)
        transaction.stage_all(Fn=values["Fn"], Mn=values["Mn"], RMn=values["RMn"])
        transaction.commit()
        self._hit_streak[branch] = 0
        return CacheExecution(
            step,
            branch,
            CachePath.WARMUP,
            ("run_all_blocks", "store_Fn", "store_Mn", "store_RMn"),
        )

    def begin_judge(self, step: int, branch: int) -> PendingJudge:
        self._validate_position(step, branch)
        if step < self.config.warmup_steps:
            raise ValueError("warmup steps do not use a cache judge")
        return PendingJudge(self, step, branch)

    def execute_step(
        self,
        step: int,
        branch: int,
        *,
        judge_score: float | None = None,
        new_state: Mapping[str, Any] | None = None,
    ) -> CacheExecution:
        if step < self.config.warmup_steps:
            return self.execute_warmup(step, branch, self._require_state(new_state))
        return self.begin_judge(step, branch).resolve(judge_score, new_state)

    def _resolve(
        self,
        step: int,
        branch: int,
        score: float | None,
        new_state: Mapping[str, Any] | None,
    ) -> CacheExecution:
        provider_decision = self.decisions.decide(DecisionContext(step, branch, score))
        forced_reason = None
        if not self.state.contains(branch):
            forced_reason = "cache_not_initialized"
        limit = self.config.max_continuous_hits
        if (
            forced_reason is None
            and provider_decision is Decision.HIT
            and limit is not None
            and self._hit_streak.get(branch, 0) >= limit
        ):
            forced_reason = "max_continuous_hits"

        if provider_decision is Decision.HIT and forced_reason is None:
            self._hit_streak[branch] = self._hit_streak.get(branch, 0) + 1
            return CacheExecution(
                step,
                branch,
                CachePath.HIT,
                ("load_Fn", "load_Mn", "run_Fn_blocks", "judge", "load_RMn", "recover_RMn"),
                provider_decision,
            )

        values = self._require_state(new_state)
        transaction = self.state.begin(branch)
        transaction.stage_all(Fn=values["Fn"], Mn=values["Mn"], RMn=values["RMn"])
        transaction.commit()
        self._hit_streak[branch] = 0
        path = CachePath.FORCED_MISS if forced_reason is not None else CachePath.MISS
        return CacheExecution(
            step,
            branch,
            path,
            (
                "load_Fn",
                "load_Mn",
                "run_Fn_blocks",
                "judge",
                "run_remaining_blocks",
                "store_Fn",
                "store_Mn",
                "store_RMn",
            ),
            provider_decision,
            forced_reason,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "hit_streak": dict(sorted(self._hit_streak.items())),
            "cache": self.state.snapshot(),
        }

    def memory_traffic(self, execution: CacheExecution) -> tuple[CacheTraffic, ...]:
        """Materialize committed state actions as byte-addressed transactions."""
        traffic: list[CacheTraffic] = []
        for action in execution.actions:
            if not (action.startswith("load_") or action.startswith("store_")):
                continue
            tensor = action.split("_", 1)[1]
            ref = self.state.read(execution.branch, tensor).value
            if not isinstance(ref, CacheTensorRef):
                raise TypeError(
                    f"{tensor} state is not a CacheTensorRef; physical traffic is undefined"
                )
            traffic.append(
                CacheTraffic(
                    action,
                    tensor,
                    ref.address,
                    ref.size_bytes,
                    action.startswith("store_"),
                    ref.memory_space,
                )
            )
        return tuple(traffic)
