"""Shared workload-precision contract for analytical and macro-event models.

FP8 is a mode on the existing BF16-sized silicon: one MAC/lane/cycle and the
same physical area are retained. The current architecture uses BF16
accumulators, partials, vector/SFU and reduction state. Numerical accuracy
and silicon timing are not validated.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    element_bytes: int
    accumulator_bytes: int
    mac_pj: float
    mac_energy_status: str


PRECISIONS = {
    "bf16": PrecisionSpec(
        "bf16", 2, 4, 0.32, "existing BF16 design coefficient",
    ),
    "fp8": PrecisionSpec(
        "fp8", 1, 2, 0.22, "estimated 7nm E4M3/BF16 MAC; BF16 accumulation/reduction; sensitivity 0.17/0.26 pJ; not silicon measurement",
    ),
}


def precision_spec(name: str) -> PrecisionSpec:
    try:
        return PRECISIONS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported precision {name!r}; choose bf16 or fp8") from exc
