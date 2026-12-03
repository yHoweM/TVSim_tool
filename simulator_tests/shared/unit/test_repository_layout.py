from __future__ import annotations

import re
from pathlib import Path

from tvsim_core.inputs import load_hardware_config

ROOT = Path(__file__).resolve().parents[3]


def test_core_package_and_experiment_directories_exist() -> None:
    expected = (
        "tvsim_core",
        "model_validation/runners/tvsim1_wan",
        "model_validation/runners/tvsim2_qwen35",
        "model_validation/evidence/tvsim1_wan",
        "model_validation/evidence/tvsim2_qwen35",
        "simulator_tests/tvsim1_wan",
        "simulator_tests/tvsim2_qwen35",
        "process/tvsim1_wan",
        "process/tvsim2_qwen35",
    )
    for relative in expected:
        assert (ROOT / relative).is_dir(), relative
    assert (ROOT / "process/tvsim2_qwen35/figures/candidates").is_dir()
    assert (ROOT / "published paper").is_dir()
    assert (ROOT / "published paper/TVSim: An event-driven simulator for text-to-video diffusion transformer.pdf").is_file()
    for legacy_package in ("tvsim", "tvsim1", "tvsim2", "papers"):
        assert not (ROOT / legacy_package).exists(), legacy_package


def test_legacy_aliases_and_generic_experiment_directories_are_absent() -> None:
    for base in ("model_validation/runners", "model_validation/evidence", "process"):
        for legacy in ("jsa_wan", "hybrid3d", "tvsim1", "tvsim2"):
            assert not (ROOT / base / legacy).exists(), f"{base}/{legacy}"
    for legacy in ("jsa_wan", "hybrid3d", "dramstacker", "tvsim1", "tvsim2"):
        assert not (ROOT / "simulator_tests" / legacy).exists(), legacy


def test_active_python_sources_use_only_the_core_package() -> None:
    pattern = re.compile(r"(?:from|import)\s+tvsim(?:[12])?(?:\.|\s|$)")
    for directory in ("tvsim_core", "model_validation/runners", "simulator_tests"):
        for path in (ROOT / directory).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_frozen_schema_namespace_is_independent_of_python_package_names() -> None:
    for directory in ("model_validation/runners/tvsim2_qwen35", "simulator_tests/tvsim2_qwen35"):
        for path in (ROOT / directory).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if "schema" in line:
                    for legacy_namespace in ('"tvsim1.', '"tvsim2.', '"tvsim_core.'):
                        assert legacy_namespace not in line, path


def test_wan_hardware_profiles_are_preserved_alongside_active_profiles() -> None:
    names = (
        "dram3d_stack",
        "dram3d_stack_pd",
        "dram3d_stack_pd_noc2t",
        "gpu_hbm3_baseline",
        "gpu_hbm3_baseline_pd",
    )
    for name in names:
        wan = load_hardware_config(name, target="tvsim1_wan")
        active = load_hardware_config(name, target="tvsim2_qwen35")
        assert wan.raw != active.raw, name
