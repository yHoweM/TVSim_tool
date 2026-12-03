from __future__ import annotations

import pytest

from tvsim_core.energy.modeled.actions import (
    Action,
    ActionCounts,
    DuplicateExternalMemoryCountError,
)
from tvsim_core.energy.modeled.model import EnergyInterval, EnergyModel
from tvsim_core.dispatch.cache_dit import CacheDiTConfig, CacheDiTRuntime, CachePath
from tvsim_core.dispatch.cache_state import CacheState, CacheTensorRef, UncommittedStateError
from tvsim_core.dispatch.decision import (
    Decision,
    DecisionContext,
    ReplayDecisionProvider,
    StatisticalDecisionProvider,
    ThresholdDecisionProvider,
)


def state(tag: str) -> dict[str, str]:
    return {"Fn": f"{tag}-fn", "Mn": f"{tag}-mn", "RMn": f"{tag}-rmn"}


def test_cfg_branch_state_and_versions_are_isolated() -> None:
    cache = CacheState()
    left = cache.begin(0)
    right = cache.begin(1)
    left.stage_all(**state("left"))
    right.stage_all(**state("right"))
    left.commit()
    right.commit()

    assert cache.read(0, "Fn").value == "left-fn"
    assert cache.read(1, "Fn").value == "right-fn"
    assert cache.versions(0) == {"Fn": 0, "Mn": 0, "RMn": 0}

    update = cache.begin(0)
    update.stage_all(**state("left_after_update"))
    update.commit()
    assert cache.versions(0) == {"Fn": 1, "Mn": 1, "RMn": 1}
    assert cache.versions(1) == {"Fn": 0, "Mn": 0, "RMn": 0}


def test_staged_state_is_not_readable_before_commit() -> None:
    cache = CacheState()
    transaction = cache.begin(0)
    transaction.stage("Fn", "pending")
    with pytest.raises(UncommittedStateError):
        transaction.read("Fn")
    with pytest.raises(KeyError, match="no committed"):
        cache.read(0, "Fn")
    transaction.commit()
    assert cache.read(0, "Fn").value == "pending"


def test_warmup_hit_miss_forced_miss_and_judge_order() -> None:
    runtime = CacheDiTRuntime(
        CacheDiTConfig(warmup_steps=1, fn_blocks=2, total_blocks=8, max_continuous_hits=1),
        ReplayDecisionProvider(["hit", "hit", "miss"]),
    )
    warmup = runtime.execute_step(0, 0, new_state=state("w"))
    assert warmup.path is CachePath.WARMUP

    pending = runtime.begin_judge(1, 0)
    assert pending.actions[-1] == "judge"
    hit = pending.resolve(0.1)
    assert hit.path is CachePath.HIT
    assert hit.actions.index("judge") < hit.actions.index("load_RMn")

    forced = runtime.execute_step(2, 0, judge_score=0.1, new_state=state("forced"))
    assert forced.path is CachePath.FORCED_MISS
    assert forced.forced_reason == "max_continuous_hits"

    miss = runtime.execute_step(3, 0, judge_score=1.0, new_state=state("miss"))
    assert miss.path is CachePath.MISS
    assert runtime.state.read(0, "RMn").value == "miss-rmn"


def test_uninitialized_branch_forces_miss_independently() -> None:
    runtime = CacheDiTRuntime(
        CacheDiTConfig(warmup_steps=0, fn_blocks=1, total_blocks=2),
        ReplayDecisionProvider({(0, 1): Decision.HIT}),
    )
    result = runtime.execute_step(0, 1, judge_score=0.0, new_state=state("b1"))
    assert result.path is CachePath.FORCED_MISS
    assert result.forced_reason == "cache_not_initialized"
    assert not runtime.state.contains(0)
    assert runtime.state.contains(1)


def test_replay_threshold_and_statistical_providers() -> None:
    context = DecisionContext(step=4, branch=1, score=0.25)
    assert ReplayDecisionProvider({(4, 1): "H"}).decide(context) is Decision.HIT
    assert ThresholdDecisionProvider(0.25).decide(context) is Decision.HIT
    assert ThresholdDecisionProvider(0.2).decide(context) is Decision.MISS
    statistical = StatisticalDecisionProvider(0.5, seed=9)
    assert statistical.decide(context) == statistical.decide(context)
    assert StatisticalDecisionProvider(0.0).decide(context) is Decision.MISS
    assert StatisticalDecisionProvider(1.0).decide(context) is Decision.HIT


def test_action_energy_breakdown_and_interval() -> None:
    counts = ActionCounts(
        [
            Action("mac", 10, "compute"),
            Action("sram_read", 4, "sram"),
            Action("lpddr_read", 2, "external_memory", "request-1"),
        ]
    )
    model = EnergyModel(
        {
            "mac": EnergyInterval(1, 2, 3),
            "sram_read": 5,
            "lpddr_read": (10, 20, 30),
        }
    )
    result = model.evaluate(counts)

    assert result.by_action["mac"] == EnergyInterval(10, 20, 30)
    assert result.by_component["sram"] == EnergyInterval.exact(20)
    assert result.by_component["external_memory"] == EnergyInterval(20, 40, 60)
    assert result.total == EnergyInterval(50, 80, 110)
    assert result.unit == "pJ"


def test_external_memory_transaction_cannot_be_double_counted() -> None:
    counts = ActionCounts()
    counts.add("dma_bytes", 64, component="external_memory", external_transaction_id="txn-7")
    with pytest.raises(DuplicateExternalMemoryCountError, match="txn-7"):
        counts.add(
            "dram_command",
            1,
            component="external_memory",
            external_transaction_id="txn-7",
        )


def test_cache_actions_materialize_physical_state_traffic() -> None:
    refs = {
        name: CacheTensorRef(name, 0x1000 + index * 0x100, 256)
        for index, name in enumerate(("Fn", "Mn", "RMn"))
    }
    runtime = CacheDiTRuntime(
        CacheDiTConfig(warmup_steps=1, fn_blocks=2, total_blocks=8),
        ReplayDecisionProvider(["hit"]),
    )
    runtime.execute_step(0, 0, new_state=refs)
    hit = runtime.execute_step(1, 0, judge_score=0.0)
    traffic = runtime.memory_traffic(hit)
    assert [(item.tensor, item.is_write) for item in traffic] == [
        ("Fn", False),
        ("Mn", False),
        ("RMn", False),
    ]
    assert sum(item.size_bytes for item in traffic) == 768
