"""Tests for tvsim_core.area die-area estimation."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tvsim_core.area import AreaConfig, AreaModel, AreaResult, to_llmcompass_device_config
from tvsim_core.area.llmcompass import LLMCompassAreaBackend


@pytest.fixture
def paper_config() -> AreaConfig:
    return AreaConfig.paper_defaults()


def test_paper_defaults_match_manuscript(paper_config: AreaConfig) -> None:
    assert paper_config.cores == 8
    assert paper_config.core_array_height == 64
    assert paper_config.core_array_width == 64
    assert paper_config.core_local_sram_kb == 128
    assert paper_config.global_sram_mb == 38
    assert paper_config.memory_capacity_gb == 35
    assert paper_config.process_node == "7nm"


def test_to_llmcompass_device_config(paper_config: AreaConfig) -> None:
    cfg = to_llmcompass_device_config(paper_config)
    device = cfg["device"]
    assert device["compute_chiplet"]["core_count"] == 8
    assert device["compute_chiplet"]["core"]["systolic_array"]["array_width"] == 64
    assert device["io"]["global_buffer_MB"] == 38
    assert device["memory"]["total_capacity_GB"] == 35


def test_area_model_paper_defaults() -> None:
    model = AreaModel.from_paper_defaults()
    result = model.estimate()

    assert result.compute_mm2 == pytest.approx(26.82, abs=0.01)
    assert result.io_mm2 == pytest.approx(114.55, abs=0.01)
    assert result.total_mm2 == pytest.approx(141.37, abs=0.01)
    assert result.peak_tops_int8 == pytest.approx(65.536, abs=0.001)
    assert result.perf_density_tops_per_mm2 == pytest.approx(0.46359, abs=0.0001)
    assert result.process_node == "7nm"
    assert "total_core_area" in result.breakdown.core
    assert "global_buffer_area" in result.breakdown.io


def test_area_result_to_dict_roundtrip() -> None:
    model = AreaModel.from_paper_defaults()
    result = model.estimate()
    d = result.to_dict()
    assert d["total_die_mm2"] == pytest.approx(141.37, abs=0.01)
    assert d["process_node"] == "7nm"
    assert "core_breakdown" in d
    assert "io_breakdown" in d
    assert "total_core_area" in d["core_breakdown"]
    assert "global_buffer_area" in d["io_breakdown"]


def test_sensitivity_sweep_shape() -> None:
    model = AreaModel.from_paper_defaults()
    rows = model.sensitivity_sweep()
    assert len(rows) == 9  # 3 nodes × 3 array dims
    for row in rows:
        assert "process_node" in row
        assert "array_dim" in row
        assert "compute_die_mm2" in row
        assert "io_die_mm2" in row
        assert "total_mm2" in row
        assert row["total_mm2"] == pytest.approx(
            row["compute_die_mm2"] + row["io_die_mm2"], abs=0.01
        )


def test_config_replace() -> None:
    cfg = AreaConfig.paper_defaults()
    cfg2 = cfg.replace(process_node="5nm", core_array_height=32, core_array_width=32)
    assert cfg2.process_node == "5nm"
    assert cfg2.core_array_height == 32
    assert cfg2.cores == cfg.cores  # unchanged


def test_backend_can_be_instantiated_without_import_side_effects() -> None:
    """Importing tvsim_core.area must not require LLMCompass to be installed."""
    backend = LLMCompassAreaBackend()
    assert backend._compute_fn is None
    assert backend._io_fn is None


def test_model_with_mock_backend() -> None:
    """AreaModel works with any backend exposing compute_die_area / io_die_area."""
    backend = MagicMock()
    backend.compute_die_area.return_value = (10.0, {"core": 1.0}, {"total": 10.0})
    backend.io_die_area.return_value = (90.0, {"io": 1.0})

    cfg = AreaConfig.paper_defaults()
    model = AreaModel(cfg, backend=backend)
    result = model.estimate()

    assert result.compute_mm2 == 10.0
    assert result.io_mm2 == 90.0
    assert result.total_mm2 == 100.0
    backend.compute_die_area.assert_called_once()
    backend.io_die_area.assert_called_once()


def test_area_result_peak_tops_with_int8() -> None:
    backend = MagicMock()
    backend.compute_die_area.return_value = (1.0, {}, {"total": 1.0})
    backend.io_die_area.return_value = (1.0, {})

    cfg = AreaConfig(
        cores=2,
        core_array_height=4,
        core_array_width=4,
        core_array_mac_per_cycle=1,
        core_local_sram_kb=64,
        global_sram_mb=1,
        global_sram_bw_per_cycle_byte=16,
        memory_capacity_gb=1,
        process_node="7nm",
        frequency_hz=1e9,
    )
    result = AreaModel(cfg, backend=backend).estimate()
    # 2*4*4*1 = 32 MAC/cycle; *2 ops/MAC *1e9 /1e12 = 0.064 TOPS
    assert result.peak_tops_int8 == pytest.approx(0.064, abs=0.001)
    assert result.perf_density_tops_per_mm2 == pytest.approx(0.032, abs=0.001)
