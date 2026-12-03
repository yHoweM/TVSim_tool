"""Modeled energy and PPA estimation backed by ``tvsim_core/inputs/`` JSON configs.

This package owns the action-count x ERT energy model, the public energy
reference table, the board-power integration helpers, and the PPA aggregator.
The runnable entry points ``run_energy`` and ``run_ppa`` load hardware and
workload parameters from ``tvsim_core.inputs`` and therefore stay in sync with the
authoritative JSON configuration tree.
"""

from __future__ import annotations

from tvsim_core.energy.modeled.actions import Action, ActionCounts
from tvsim_core.energy.modeled.model import EnergyBreakdown, EnergyInterval, EnergyModel
from tvsim_core.energy.modeled.ppa import PPAComponent, PPASummary, aggregate_ppa
from tvsim_core.energy.modeled.public_ert import (
    PUBLIC_ERT,
    PUBLIC_ERT_CITATIONS,
    PUBLIC_ERT_NOTES,
    PUBLIC_ERT_UNITS,
    PublicERTEntry,
    assert_public_ert_complete,
    public_ert_records,
)

__all__ = [
    "Action",
    "ActionCounts",
    "EnergyBreakdown",
    "EnergyInterval",
    "EnergyModel",
    "PPAComponent",
    "PPASummary",
    "PUBLIC_ERT",
    "PUBLIC_ERT_CITATIONS",
    "PUBLIC_ERT_NOTES",
    "PUBLIC_ERT_UNITS",
    "PublicERTEntry",
    "aggregate_ppa",
    "assert_public_ert_complete",
    "public_ert_records",
]
