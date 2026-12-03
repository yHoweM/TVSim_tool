"""Action-count ledger used by the action-level energy model."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Iterator, Mapping


class DuplicateExternalMemoryCountError(ValueError):
    """The same physical external-memory transaction was counted twice."""


@dataclass(frozen=True)
class Action:
    name: str
    count: float = 1.0
    component: str = "unclassified"
    external_transaction_id: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("action name must be non-empty")
        if self.count < 0:
            raise ValueError("action count must be non-negative")
        if self.external_transaction_id == "":
            raise ValueError("external_transaction_id must be non-empty when supplied")


class ActionCounts:
    """Accumulates actions and guards external-memory accounting identity."""

    def __init__(self, actions: Iterable[Action] = ()) -> None:
        self._counts: dict[str, float] = {}
        self._components: dict[str, str] = {}
        self._external_ids: set[str] = set()
        for action in actions:
            self.add_action(action)

    def add(
        self,
        name: str,
        count: float = 1.0,
        *,
        component: str = "unclassified",
        external_transaction_id: str | None = None,
    ) -> None:
        self.add_action(Action(name, count, component, external_transaction_id))

    def add_action(self, action: Action) -> None:
        previous_component = self._components.get(action.name)
        if previous_component is not None and previous_component != action.component:
            raise ValueError(
                f"action {action.name!r} assigned to both "
                f"{previous_component!r} and {action.component!r}"
            )
        transaction_id = action.external_transaction_id
        if transaction_id is not None:
            if transaction_id in self._external_ids:
                raise DuplicateExternalMemoryCountError(
                    f"external-memory transaction counted twice: {transaction_id}"
                )
            self._external_ids.add(transaction_id)
        self._components[action.name] = action.component
        self._counts[action.name] = self._counts.get(action.name, 0.0) + action.count

    @property
    def counts(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self._counts))

    @property
    def components(self) -> Mapping[str, str]:
        return MappingProxyType(dict(self._components))

    def component_for(self, name: str) -> str:
        return self._components[name]

    def __iter__(self) -> Iterator[tuple[str, float]]:
        return iter(sorted(self._counts.items()))

    def __len__(self) -> int:
        return len(self._counts)
