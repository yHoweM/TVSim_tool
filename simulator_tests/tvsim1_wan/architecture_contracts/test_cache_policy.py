"""Cache-DiT policy-prediction semantics.

Verifies that given real judge scores, TVSim's decision logic (threshold,
max-continuous-hits, forced-refresh, cache-not-initialized) produces 100%
correct HIT/MISS/FORCED_MISS classification, continuous-HIT counts, and
branch-local state isolation.

Gate: 100% decision accuracy given real scores — any failure is a semantic bug.
"""

from __future__ import annotations

import pytest

from tvsim_core.dispatch.cache_dit import (
    CacheDiTConfig,
    CacheDiTRuntime,
    CachePath,
)
from tvsim_core.dispatch.cache_state import CacheState, CacheTensorRef
from tvsim_core.dispatch.decision import (
    Decision,
    DecisionContext,
    ThresholdDecisionProvider,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _refs(branch: int) -> dict[str, CacheTensorRef]:
    base = 0x100000 + branch * 0x10000
    return {
        name: CacheTensorRef(name, base + i * 0x1000, 1024, "bf16")
        for i, name in enumerate(("Fn", "Mn", "RMn"))
    }


def _run_trace(
    scores: list[float],
    *,
    threshold: float = 0.24,
    max_hits: int | None = 6,
    warmup: int = 1,
    fn_blocks: int = 2,
    total_blocks: int = 40,
    branches: int = 2,
) -> list[list[CachePath]]:
    """Run a score trace through ThresholdDecisionProvider + forced-refresh.

    Returns per-step, per-branch CachePath values.
    """
    provider = ThresholdDecisionProvider(threshold)
    runtime = CacheDiTRuntime(
        CacheDiTConfig(
            warmup_steps=warmup,
            fn_blocks=fn_blocks,
            total_blocks=total_blocks,
            max_continuous_hits=max_hits,
        ),
        provider,
    )
    all_paths: list[list[CachePath]] = []
    for step in range(len(scores)):
        step_paths: list[CachePath] = []
        for branch in range(branches):
            refs = _refs(branch)
            exec_ = runtime.execute_step(
                step,
                branch,
                judge_score=scores[step],
                new_state=refs if step < warmup else (refs if True else None),
            )
            step_paths.append(exec_.path)
        all_paths.append(step_paths)
    return all_paths


# ---------------------------------------------------------------------------
# Test 1: Threshold classification — score ≤ threshold → HIT, else MISS
# ---------------------------------------------------------------------------

def test_threshold_classification_is_correct():
    """Given score ρ, HIT iff ρ ≤ threshold (hit_when_equal=True)."""
    provider = ThresholdDecisionProvider(0.24)
    runtime = CacheDiTRuntime(
        CacheDiTConfig(warmup_steps=1, fn_blocks=1, total_blocks=2),
        provider,
    )
    refs = _refs(0)
    # Warmup first to initialize cache (step 0, warmup_steps=1)
    runtime.execute_step(0, 0, judge_score=None, new_state=refs)

    test_cases = [
        (0.00, Decision.HIT),   # well below
        (0.10, Decision.HIT),
        (0.20, Decision.HIT),
        (0.24, Decision.HIT),   # equal → HIT (hit_when_equal=True)
        (0.25, Decision.MISS),  # just above → MISS
        (0.50, Decision.MISS),
        (1.00, Decision.MISS),
    ]
    for step, (score, expected_raw) in enumerate(test_cases, start=1):
        exec_ = runtime.execute_step(step, 0, judge_score=score, new_state=refs)
        if expected_raw is Decision.HIT:
            assert exec_.path is CachePath.HIT, f"score={score} should be HIT"
        else:
            assert exec_.path in (CachePath.MISS, CachePath.FORCED_MISS), \
                f"score={score} should be MISS/FORCED_MISS, got {exec_.path}"


# ---------------------------------------------------------------------------
# Test 2: Max-continuous-hits forced refresh
# ---------------------------------------------------------------------------

def test_max_continuous_hits_forces_refresh():
    """After max_continuous_hits consecutive HITs, next HIT is forced to MISS."""
    runtime = CacheDiTRuntime(
        CacheDiTConfig(
            warmup_steps=1, fn_blocks=2, total_blocks=40,
            max_continuous_hits=3,
        ),
        ThresholdDecisionProvider(0.24),
    )
    refs = _refs(0)
    # Step 0: warmup
    runtime.execute_step(0, 0, judge_score=None, new_state=refs)

    # Steps 1-3: three HITs (score well below threshold)
    for step in (1, 2, 3):
        exec_ = runtime.execute_step(step, 0, judge_score=0.10, new_state=refs)
        assert exec_.path is CachePath.HIT, f"step {step} should be HIT"

    # Step 4: score still below threshold, but streak=3==limit → FORCED_MISS
    exec_ = runtime.execute_step(4, 0, judge_score=0.10, new_state=refs)
    assert exec_.path is CachePath.FORCED_MISS, \
        "step 4 should be FORCED_MISS (max_continuous_hits reached)"
    assert exec_.forced_reason == "max_continuous_hits"

    # Step 5: streak reset, score below threshold → HIT again
    exec_ = runtime.execute_step(5, 0, judge_score=0.10, new_state=refs)
    assert exec_.path is CachePath.HIT, \
        "step 5 should be HIT again after forced refresh"


# ---------------------------------------------------------------------------
# Test 3: Cache-not-initialized forced miss
# ---------------------------------------------------------------------------

def test_uninitialized_cache_forces_miss():
    """Branch with no prior warmup is forced to MISS even if score says HIT."""
    runtime = CacheDiTRuntime(
        CacheDiTConfig(warmup_steps=1, fn_blocks=2, total_blocks=40),
        ThresholdDecisionProvider(0.24),
    )
    # Warmup branch 0 at step 0
    refs0 = _refs(0)
    runtime.execute_step(0, 0, judge_score=None, new_state=refs0)

    # Branch 1 at step 1: no warmup for this branch, score says HIT → forced MISS
    refs1 = _refs(1)
    exec_ = runtime.execute_step(1, 1, judge_score=0.10, new_state=refs1)
    assert exec_.path is CachePath.FORCED_MISS
    assert exec_.forced_reason == "cache_not_initialized"


# ---------------------------------------------------------------------------
# Test 4: Continuous HIT count tracking
# ---------------------------------------------------------------------------

def test_hit_streak_tracking():
    """_hit_streak increments on HIT, resets on MISS/FORCED_MISS."""
    runtime = CacheDiTRuntime(
        CacheDiTConfig(
            warmup_steps=1, fn_blocks=2, total_blocks=40,
            max_continuous_hits=10,  # high limit so no forced refresh
        ),
        ThresholdDecisionProvider(0.24),
    )
    refs = _refs(0)
    runtime.execute_step(0, 0, judge_score=None, new_state=refs)

    # 5 HITs
    for step in range(1, 6):
        runtime.execute_step(step, 0, judge_score=0.10, new_state=refs)
    assert runtime._hit_streak[0] == 5, f"streak should be 5, got {runtime._hit_streak[0]}"

    # 1 MISS
    runtime.execute_step(6, 0, judge_score=0.50, new_state=refs)
    assert runtime._hit_streak[0] == 0, "streak should reset to 0 after MISS"

    # 3 more HITs
    for step in range(7, 10):
        runtime.execute_step(step, 0, judge_score=0.10, new_state=refs)
    assert runtime._hit_streak[0] == 3, f"streak should be 3, got {runtime._hit_streak[0]}"


# ---------------------------------------------------------------------------
# Test 5: Branch isolation — independent streaks and state
# ---------------------------------------------------------------------------

def test_branch_independent_streaks():
    """HIT streaks are tracked independently per branch."""
    runtime = CacheDiTRuntime(
        CacheDiTConfig(
            warmup_steps=1, fn_blocks=2, total_blocks=40,
            max_continuous_hits=3,
        ),
        ThresholdDecisionProvider(0.24),
    )
    refs0 = _refs(0)
    refs1 = _refs(1)
    # Warmup both branches
    runtime.execute_step(0, 0, judge_score=None, new_state=refs0)
    runtime.execute_step(0, 1, judge_score=None, new_state=refs1)

    # Branch 0: 3 HITs → streak=3
    for step in (1, 2, 3):
        runtime.execute_step(step, 0, judge_score=0.10, new_state=refs0)
    assert runtime._hit_streak[0] == 3

    # Branch 1: only 1 HIT → streak=1
    runtime.execute_step(1, 1, judge_score=0.10, new_state=refs1)
    assert runtime._hit_streak[1] == 1

    # Branch 0: next HIT → FORCED_MISS (streak=3==limit)
    exec_ = runtime.execute_step(4, 0, judge_score=0.10, new_state=refs0)
    assert exec_.path is CachePath.FORCED_MISS

    # Branch 1: still has room → HIT
    exec_ = runtime.execute_step(2, 1, judge_score=0.10, new_state=refs1)
    assert exec_.path is CachePath.HIT


# ---------------------------------------------------------------------------
# Test 6: Full trace replay — 100% decision accuracy
# ---------------------------------------------------------------------------

def test_full_trace_decision_accuracy():
    """Replay a realistic 10-step trace with mixed scores; verify every
    decision matches the expected W/H/M/FORCED_MISS sequence.

    This is the Task B gate: 100% accuracy given real scores.
    """
    # Simulate a real trace: warmup + mixed scores
    # threshold=0.24, max_hits=3
    scores = [None, 0.10, 0.15, 0.20, 0.10, 0.30, 0.12, 0.18, 0.22, 0.10]
    #                    H     H     H     H(F!)  M     H     H     H     H(F!)
    # Step 0: W (warmup, no score)
    # Step 1: score=0.10 ≤ 0.24 → HIT (streak=1)
    # Step 2: score=0.15 ≤ 0.24 → HIT (streak=2)
    # Step 3: score=0.20 ≤ 0.24 → HIT (streak=3)
    # Step 4: score=0.10 ≤ 0.24, but streak=3==limit → FORCED_MISS (streak→0)
    # Step 5: score=0.30 > 0.24 → MISS (streak→0)
    # Step 6: score=0.12 ≤ 0.24 → HIT (streak=1)
    # Step 7: score=0.18 ≤ 0.24 → HIT (streak=2)
    # Step 8: score=0.22 ≤ 0.24 → HIT (streak=3)
    # Step 9: score=0.10 ≤ 0.24, but streak=3==limit → FORCED_MISS (streak→0)
    expected = [
        CachePath.WARMUP,
        CachePath.HIT,
        CachePath.HIT,
        CachePath.HIT,
        CachePath.FORCED_MISS,
        CachePath.MISS,
        CachePath.HIT,
        CachePath.HIT,
        CachePath.HIT,
        CachePath.FORCED_MISS,
    ]

    runtime = CacheDiTRuntime(
        CacheDiTConfig(
            warmup_steps=1, fn_blocks=2, total_blocks=40,
            max_continuous_hits=3,
        ),
        ThresholdDecisionProvider(0.24),
    )
    refs = _refs(0)

    for step, (score, exp_path) in enumerate(zip(scores, expected)):
        # Always pass refs as new_state; HIT path ignores it, MISS/FORCED_MISS uses it
        exec_ = runtime.execute_step(step, 0, judge_score=score, new_state=refs)
        assert exec_.path is exp_path, \
            f"step {step}: expected {exp_path.value}, got {exec_.path.value}"


# ---------------------------------------------------------------------------
# Test 7: FORCED_MISS vs MISS distinction
# ---------------------------------------------------------------------------

def test_forced_miss_vs_natural_miss():
    """FORCED_MISS has forced_reason set; natural MISS does not."""
    runtime = CacheDiTRuntime(
        CacheDiTConfig(
            warmup_steps=1, fn_blocks=2, total_blocks=40,
            max_continuous_hits=2,
        ),
        ThresholdDecisionProvider(0.24),
    )
    refs = _refs(0)
    runtime.execute_step(0, 0, judge_score=None, new_state=refs)

    # 2 HITs → streak=2==limit
    runtime.execute_step(1, 0, judge_score=0.10, new_state=refs)
    runtime.execute_step(2, 0, judge_score=0.10, new_state=refs)

    # Step 3: score below threshold but streak at limit → FORCED_MISS
    exec_fm = runtime.execute_step(3, 0, judge_score=0.10, new_state=refs)
    assert exec_fm.path is CachePath.FORCED_MISS
    assert exec_fm.forced_reason == "max_continuous_hits"

    # Step 4: score above threshold → natural MISS
    exec_m = runtime.execute_step(4, 0, judge_score=0.50, new_state=refs)
    assert exec_m.path is CachePath.MISS
    assert exec_m.forced_reason is None


# ---------------------------------------------------------------------------
# Test 8: Production config values (threshold=0.24, max_hits=6)
# ---------------------------------------------------------------------------

def test_production_config_decision_accuracy():
    """Verify decision logic with production hyperparameters from workload.json:
    cache_threshold=0.24, max_continuous_cached_steps=6, fn_blocks=2.
    """
    runtime = CacheDiTRuntime(
        CacheDiTConfig(
            warmup_steps=1, fn_blocks=2, total_blocks=40,
            max_continuous_hits=6,
        ),
        ThresholdDecisionProvider(0.24),
    )
    refs = _refs(0)
    runtime.execute_step(0, 0, judge_score=None, new_state=refs)

    # 6 consecutive HITs (all scores ≤ 0.24)
    for step in range(1, 7):
        exec_ = runtime.execute_step(step, 0, judge_score=0.15, new_state=refs)
        assert exec_.path is CachePath.HIT, f"step {step} should be HIT"

    # Step 7: 7th HIT attempt → FORCED_MISS (streak=6==limit)
    exec_ = runtime.execute_step(7, 0, judge_score=0.15, new_state=refs)
    assert exec_.path is CachePath.FORCED_MISS
    assert exec_.forced_reason == "max_continuous_hits"
    assert runtime._hit_streak[0] == 0  # reset after forced miss


# ---------------------------------------------------------------------------
# Test 9: Snapshot reproducibility
# ---------------------------------------------------------------------------

def test_snapshot_captures_decision_state():
    """Snapshot records hit_streak and cache state for auditability."""
    runtime = CacheDiTRuntime(
        CacheDiTConfig(
            warmup_steps=1, fn_blocks=2, total_blocks=40,
            max_continuous_hits=6,
        ),
        ThresholdDecisionProvider(0.24),
    )
    refs = _refs(0)
    runtime.execute_step(0, 0, judge_score=None, new_state=refs)
    runtime.execute_step(1, 0, judge_score=0.10, new_state=refs)
    runtime.execute_step(2, 0, judge_score=0.10, new_state=refs)

    snap = runtime.snapshot()
    assert snap["hit_streak"][0] == 2
    assert "Fn" in snap["cache"][0] or 0 in snap["cache"]
