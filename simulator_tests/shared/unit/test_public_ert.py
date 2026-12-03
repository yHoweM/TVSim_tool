from __future__ import annotations

import pytest

from tvsim_core.energy.modeled.actions import ActionCounts
from tvsim_core.energy.modeled.model import EnergyInterval, EnergyModel
from tvsim_core.energy.modeled.public_ert import (
    PUBLIC_ERT,
    PUBLIC_ERT_CITATIONS,
    PUBLIC_ERT_NOTES,
    PUBLIC_ERT_UNITS,
    PublicERTEntry,
    assert_public_ert_complete,
    public_ert_records,
)


REQUIRED_ACTIONS = (
    "mac_bf16",
    "vector_op",
    "lpddr5_read_byte",
    "lpddr5_write_byte",
    "hb_wmem_read_byte",
    "hb_wmem_write_byte",
)


def test_public_ert_covers_all_required_actions() -> None:
    assert_public_ert_complete(REQUIRED_ACTIONS)


def test_public_ert_every_entry_has_citation_and_notes() -> None:
    for name in PUBLIC_ERT:
        assert PUBLIC_ERT_CITATIONS[name], f"missing citation for {name}"
        assert PUBLIC_ERT_NOTES[name], f"missing notes for {name}"
        assert PUBLIC_ERT_UNITS[name], f"missing unit for {name}"


def test_public_ert_intervals_are_ordered_and_positive() -> None:
    for entry in public_ert_records():
        iv = entry.interval
        assert iv.low > 0, f"{entry.name} low must be positive"
        assert iv.low <= iv.typical <= iv.high, f"{entry.name} interval not ordered"


def test_public_ert_hb_wmem_is_cheaper_than_lpddr5() -> None:
    """The core physical assumption behind the 3D energy benefit: HB-WMEM
    must be cheaper per byte than LPDDR5 for both read and write."""
    assert PUBLIC_ERT["hb_wmem_read_byte"].typical < PUBLIC_ERT["lpddr5_read_byte"].typical
    assert PUBLIC_ERT["hb_wmem_write_byte"].typical < PUBLIC_ERT["lpddr5_write_byte"].typical


def test_public_ert_write_is_not_cheaper_than_read() -> None:
    """Write energy should be >= read energy for both tiers (write drivers + termination)."""
    assert PUBLIC_ERT["lpddr5_write_byte"].typical >= PUBLIC_ERT["lpddr5_read_byte"].typical
    assert PUBLIC_ERT["hb_wmem_write_byte"].typical >= PUBLIC_ERT["hb_wmem_read_byte"].typical


def test_public_ert_works_with_energy_model() -> None:
    counts = ActionCounts()
    counts.add("mac_bf16", 1_000_000, component="pe_array")
    counts.add("vector_op", 100_000, component="vector_pipeline")
    counts.add("lpddr5_read_byte", 1_000, component="lpddr5")
    counts.add("lpddr5_write_byte", 1_000, component="lpddr5")
    counts.add("hb_wmem_read_byte", 1_000, component="hb_wmem")
    counts.add("hb_wmem_write_byte", 1_000, component="hb_wmem")
    model = EnergyModel(PUBLIC_ERT, unit="pJ")
    result = model.evaluate(counts)
    # Sanity: total energy must be positive and dominated by MAC.
    assert result.total.typical > 0
    assert result.by_component["pe_array"].typical > result.by_component["hb_wmem"].typical


def test_public_ert_entry_rejects_missing_source() -> None:
    with pytest.raises(ValueError, match="source"):
        PublicERTEntry(
            name="bad",
            interval=EnergyInterval.exact(1.0),
            unit="pJ",
            source="",
            notes="missing source",
        )
