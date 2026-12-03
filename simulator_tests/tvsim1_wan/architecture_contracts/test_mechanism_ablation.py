"""Equal-caliber mechanism-ablation invariant tests."""

from __future__ import annotations

import pytest


def test_ablation_invariants_pass():
    """Verify that all ablation levels have consistent gemm_macs, vector_elements, memory_bytes."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    path = root / "model_validation" / "evidence" / "mechanism_ablation.json"
    if not path.exists():
        pytest.skip(
            "mechanism_ablation.json not found; run "
            "model_validation/runners/tvsim1_wan/run_mechanism_ablation.py"
        )
    data = json.loads(path.read_text())
    assert data["invariants_passed"], f"Invariant violations: {data['invariant_errors']}"


def test_ablation_models_present():
    """Verify all nine semantic models are present in the ablation results."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    path = root / "model_validation" / "evidence" / "mechanism_ablation.json"
    if not path.exists():
        pytest.skip("mechanism_ablation.json not found")
    data = json.loads(path.read_text())
    models = {r["level"] for r in data["results"]}
    expected = {
        "aggregate_roofline",
        "per_operator_roofline",
        "single_core_event_dispatch",
        "multicore_tile_scheduler",
        "banked_sram_contention",
        "noc_dma_contention",
        "offchip_bandwidth_queue",
        "ramulator_lpddr5",
        "hierarchical_dispatch",
    }
    assert expected <= models, f"Missing models: {expected - models}"


def test_multicore_scheduler_faster_than_single_core():
    """Eight-core scheduling should beat single-core dispatch on parallel work."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    path = root / "model_validation" / "evidence" / "mechanism_ablation.json"
    if not path.exists():
        pytest.skip("mechanism_ablation.json not found")
    data = json.loads(path.read_text())
    results = {r["level"]: r for r in data["results"]}
    single_core = results.get("single_core_event_dispatch", {}).get("makespan_ps")
    multicore = results.get("multicore_tile_scheduler", {}).get("makespan_ps")
    if single_core and multicore:
        assert multicore < single_core


def test_banked_sram_not_faster_than_unconstrained_multicore():
    """Adding banked-SRAM contention cannot improve multicore makespan."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    path = root / "model_validation" / "evidence" / "mechanism_ablation.json"
    if not path.exists():
        pytest.skip("mechanism_ablation.json not found")
    data = json.loads(path.read_text())
    results = {r["level"]: r for r in data["results"]}
    multicore = results.get("multicore_tile_scheduler", {}).get("makespan_ps")
    banked_sram = results.get("banked_sram_contention", {}).get("makespan_ps")
    if multicore and banked_sram:
        assert banked_sram >= multicore
