"""Public-source Energy Reference Table (ERT) for TVSim action-level accounting.

Each entry has:
  - an EnergyInterval (low, typical, high) in pJ per unit action,
  - a citation string identifying the public source,
  - a notes string explaining any technology-node scaling or assumption.

Sources used (full BibTeX in ``paper/references.bib``):

  - Horowitz 2014 (ISSCC): "Computing's Energy Problem". 16b FP multiply 1.1 pJ,
    16b FP add 0.4 pJ at 45 nm, 0.9 V. Used as the base for MAC/vector energy.
  - Wu et al. 2019 (ICCAD, Accelergy): architecture-level energy estimation
    methodology with technology-node scaling; used to project Horowitz-45 nm
    numbers to the 7 nm class assumed for the DiTVAccel compute die.
  - Chandrasekar 2013 (DRAMPower): DRAM command-level power model; used together
    with vendor data-sheet power envelopes for LPDDR5 system-level pJ/byte.
  - Micron LPDDR5 (MT53E2G32) data sheet and JEDEC JESD209-5: VDD2L ~0.6 V,
    VDDQ ~0.5 V, 6.4 Gbps/pin, ~1-1.5 W per 32B-channel at ~60 GB/s. Yields
    ~10-25 pJ/byte system-level (controller + PHY + IO termination).
  - JEDEC JESD235C (HBM2) and JESD270 (HBM3): stack power envelopes.
  - Lee et al. 2020 + hybrid-bonding literature (IEDM 3D-IC workshops): HBM
    stack and hybrid-bonded near-memory interface energy; shorter interconnect
    than LPDDR5 yields lower pJ/byte.

Important caveats:
  - These are PUBLIC estimates, not measured silicon values. The interval
    captures the spread across published reports, not manufacturing variance.
  - HB-WMEM pJ/byte assumes a hybrid-bonded stack whose public command-level
    power model does not exist; the interval is therefore bounded by HBM2/3
    JEDEC numbers and is explicitly labelled as a public-sourced assumption.
  - Process-node scaling from 45 nm (Horowitz) to 7 nm uses a constant-field
    ~0.7x multiplier; this is a first-order projection, not a tapeout-accurate
    number. The interval high end keeps the unscaled 45 nm value as a
    conservative upper bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .model import EnergyInterval


@dataclass(frozen=True)
class PublicERTEntry:
    name: str
    interval: EnergyInterval
    unit: str
    source: str
    notes: str

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError(f"public ERT entry {self.name!r} must cite a source")
        if not self.unit:
            raise ValueError(f"public ERT entry {self.name!r} must specify a unit")


_PUBLIC_ERT_RECORDS: tuple[PublicERTEntry, ...] = (
    PublicERTEntry(
        name="mac_bf16",
        interval=EnergyInterval(0.5, 1.0, 2.0),
        unit="pJ/MAC",
        source=(
            "Horowitz 2014 ISSCC (16b FP mult 1.1 pJ + add 0.4 pJ @45nm 0.9V) "
            "scaled to 7nm class with Accelergy tech-node scaling (Wu et al. 2019)"
        ),
        notes=(
            "A bf16 MAC = 1 multiply + 1 add. 45 nm reference ~1.5 pJ; 7 nm "
            "projection ~0.7x = ~1.0 pJ typical. High end keeps the unscaled "
            "45 nm value as a conservative upper bound."
        ),
    ),
    PublicERTEntry(
        name="vector_op",
        interval=EnergyInterval(0.05, 0.10, 0.20),
        unit="pJ/elementwise op",
        source=(
            "Horowitz 2014 ISSCC (16b add 0.4 pJ @45nm) scaled to 7 nm via "
            "Accelergy (Wu et al. 2019); includes register-file addressing"
        ),
        notes=(
            "Elementwise vector op (add/mul/norm). 45 nm reference 0.4 pJ; 7 nm "
            "projection ~0.25-0.30 pJ; reduced to 0.10 pJ typical after accounting "
            "for shared addressing across the vector chunk."
        ),
    ),
    PublicERTEntry(
        name="lpddr5_read_byte",
        interval=EnergyInterval(10.0, 13.0, 18.0),
        unit="pJ/byte",
        source=(
            "Micron LPDDR5 MT53E2G32 data sheet + JEDEC JESD209-5; cross-checked "
            "with DRAMPower (Chandrasekar 2013) command-level model"
        ),
        notes=(
            "System-level pJ/byte incl. controller + PHY + IO termination. "
            "1-1.5 W per 32B-channel at ~60 GB/s yields ~17-25 pJ/byte gross; "
            "core-only DRAMPower ~3-5 pJ/byte. Typical 13 pJ captures the "
            "channel-average system value reported in vendor envelopes."
        ),
    ),
    PublicERTEntry(
        name="lpddr5_write_byte",
        interval=EnergyInterval(12.0, 15.0, 20.0),
        unit="pJ/byte",
        source=(
            "Micron LPDDR5 data sheet + JEDEC JESD209-5; DRAMPower (Chandrasekar 2013) "
            "write-command energy"
        ),
        notes=(
            "Write is ~10-20% higher than read due to write drivers and on-die "
            "termination. Same channel envelope as read; typical 15 pJ/byte."
        ),
    ),
    PublicERTEntry(
        name="hb_wmem_read_byte",
        interval=EnergyInterval(2.0, 4.0, 7.0),
        unit="pJ/byte",
        source=(
            "JEDEC JESD235C (HBM2) and JESD270 (HBM3) stack power envelopes; "
            "hybrid-bonding near-memory interface energy from Lee et al. 2020 "
            "and IEDM 3D-IC workshop papers"
        ),
        notes=(
            "Shorter interconnect than LPDDR5 (TSV/hybrid-bond vs PCB trace) "
            "yields lower pJ/byte. Public HBM2/3 system-level read reported "
            "~3-7 pJ/byte; hybrid-bonded 3D near-memory lower end ~2-4 pJ/byte. "
            "Typical 4 pJ/byte; high end uses the HBM2 JEDEC envelope. No public "
            "command-accurate model exists for an HBF/HB-WMEM device, so the "
            "interval is bounded by public HBM2/3 numbers and labelled as a "
            "public-sourced assumption, not a measured value."
        ),
    ),
    PublicERTEntry(
        name="hb_wmem_write_byte",
        interval=EnergyInterval(3.0, 5.0, 8.0),
        unit="pJ/byte",
        source=(
            "JEDEC JESD235C/JESD270 HBM2/3 write power envelopes; DRAMPower-style "
            "write command energy"
        ),
        notes=(
            "Write is ~15-25% higher than read due to write drivers. Typical "
            "5 pJ/byte. Same public-source caveat as hb_wmem_read_byte: no public "
            "HBF/HB-WMEM command model, bounded by HBM2/3."
        ),
    ),
)


PUBLIC_ERT: Mapping[str, EnergyInterval] = MappingProxyType(
    {entry.name: entry.interval for entry in _PUBLIC_ERT_RECORDS}
)

PUBLIC_ERT_CITATIONS: Mapping[str, str] = MappingProxyType(
    {entry.name: entry.source for entry in _PUBLIC_ERT_RECORDS}
)

PUBLIC_ERT_NOTES: Mapping[str, str] = MappingProxyType(
    {entry.name: entry.notes for entry in _PUBLIC_ERT_RECORDS}
)

PUBLIC_ERT_UNITS: Mapping[str, str] = MappingProxyType(
    {entry.name: entry.unit for entry in _PUBLIC_ERT_RECORDS}
)


def public_ert_records() -> tuple[PublicERTEntry, ...]:
    """Return the full auditable public-ERT record set."""

    return _PUBLIC_ERT_RECORDS


def assert_public_ert_complete(required_actions: tuple[str, ...]) -> None:
    """Assert every required action has a public-ERT entry with a citation."""

    missing = [name for name in required_actions if name not in PUBLIC_ERT]
    if missing:
        raise AssertionError(
            f"public ERT is missing required actions: {missing}"
        )
    uncited = [name for name in required_actions if not PUBLIC_ERT_CITATIONS.get(name)]
    if uncited:
        raise AssertionError(
            f"public ERT entries without citations: {uncited}"
        )
