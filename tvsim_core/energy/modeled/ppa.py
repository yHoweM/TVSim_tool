"""Public-parameter PPA aggregation with uncertainty intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .model import EnergyInterval


@dataclass(frozen=True)
class PPAComponent:
    name: str
    area_mm2: EnergyInterval
    dynamic_power_w: EnergyInterval
    leakage_power_w: EnergyInterval
    source: str
    status: str

    def __post_init__(self) -> None:
        if not self.name or not self.source:
            raise ValueError("PPA component requires a name and auditable source")
        if self.status not in {"public_paper", "public_tool", "synthetic_assumption"}:
            raise ValueError(f"invalid PPA provenance status {self.status}")


@dataclass(frozen=True)
class PPASummary:
    area_mm2: EnergyInterval
    dynamic_power_w: EnergyInterval
    leakage_power_w: EnergyInterval
    total_power_w: EnergyInterval


def aggregate_ppa(components: Iterable[PPAComponent]) -> PPASummary:
    zero = EnergyInterval.exact(0.0)
    area = dynamic = leakage = zero
    names: set[str] = set()
    for component in components:
        if component.name in names:
            raise ValueError(f"duplicate PPA component {component.name}")
        names.add(component.name)
        area += component.area_mm2
        dynamic += component.dynamic_power_w
        leakage += component.leakage_power_w
    return PPASummary(area, dynamic, leakage, dynamic + leakage)
