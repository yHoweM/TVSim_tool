from __future__ import annotations

import pytest

from tvsim_core.energy.modeled.model import EnergyInterval
from tvsim_core.energy.modeled.ppa import PPAComponent, aggregate_ppa


def test_ppa_aggregation_preserves_uncertainty() -> None:
    components = [
        PPAComponent(
            "pe",
            EnergyInterval(1, 2, 3),
            EnergyInterval(4, 5, 6),
            EnergyInterval(0.1, 0.2, 0.3),
            "public synthesis report",
            "public_paper",
        ),
        PPAComponent(
            "sram",
            EnergyInterval(2, 3, 4),
            EnergyInterval(1, 2, 3),
            EnergyInterval(0.2, 0.3, 0.4),
            "CACTI configuration hash",
            "public_tool",
        ),
    ]
    summary = aggregate_ppa(components)
    assert summary.area_mm2 == EnergyInterval(3, 5, 7)
    assert summary.total_power_w == EnergyInterval(5.3, 7.5, 9.7)


def test_ppa_rejects_missing_sources() -> None:
    with pytest.raises(ValueError, match="source"):
        PPAComponent(
            "invalid",
            EnergyInterval.exact(1),
            EnergyInterval.exact(1),
            EnergyInterval.exact(1),
            "",
            "public_paper",
        )
