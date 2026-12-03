"""Auditable action-count × ERT energy accounting."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .actions import ActionCounts


@dataclass(frozen=True)
class EnergyInterval:
    low: float
    typical: float
    high: float

    def __post_init__(self) -> None:
        if self.low < 0 or not self.low <= self.typical <= self.high:
            raise ValueError("energy interval must satisfy 0 <= low <= typical <= high")

    @classmethod
    def exact(cls, value: float) -> "EnergyInterval":
        return cls(value, value, value)

    def __add__(self, other: "EnergyInterval") -> "EnergyInterval":
        return EnergyInterval(
            self.low + other.low,
            self.typical + other.typical,
            self.high + other.high,
        )

    def __mul__(self, count: float) -> "EnergyInterval":
        if count < 0:
            raise ValueError("action count must be non-negative")
        return EnergyInterval(self.low * count, self.typical * count, self.high * count)

    __rmul__ = __mul__


@dataclass(frozen=True)
class EnergyBreakdown:
    by_action: Mapping[str, EnergyInterval]
    by_component: Mapping[str, EnergyInterval]
    total: EnergyInterval
    unit: str


class EnergyModel:
    """Apply an energy reference table (ERT) to validated action counts."""

    def __init__(
        self,
        ert: Mapping[str, EnergyInterval | float | tuple[float, float, float]],
        *,
        unit: str = "pJ",
    ) -> None:
        if not unit:
            raise ValueError("energy unit must be non-empty")
        self.unit = unit
        self.ert = MappingProxyType(
            {name: self._coerce_interval(value) for name, value in ert.items()}
        )

    @staticmethod
    def _coerce_interval(
        value: EnergyInterval | float | tuple[float, float, float],
    ) -> EnergyInterval:
        if isinstance(value, EnergyInterval):
            return value
        if isinstance(value, tuple):
            if len(value) != 3:
                raise ValueError("ERT tuple must be (low, typical, high)")
            return EnergyInterval(*value)
        return EnergyInterval.exact(float(value))

    def evaluate(self, actions: ActionCounts) -> EnergyBreakdown:
        zero = EnergyInterval.exact(0.0)
        by_action: dict[str, EnergyInterval] = {}
        by_component: dict[str, EnergyInterval] = {}
        for name, count in actions:
            try:
                energy = self.ert[name] * count
            except KeyError as error:
                raise KeyError(f"ERT is missing action {name!r}") from error
            by_action[name] = energy
            component = actions.component_for(name)
            by_component[component] = by_component.get(component, zero) + energy
        total = zero
        for energy in by_action.values():
            total += energy
        return EnergyBreakdown(
            MappingProxyType(by_action),
            MappingProxyType(by_component),
            total,
            self.unit,
        )
