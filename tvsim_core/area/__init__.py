"""Die-area estimation for the TVSim modeled ASIC.

The area model is architecturally optional: ``tvsim_core.area`` can always be
imported, but the LLMCompass-based backend raises a clear runtime error if
LLMCompass/scalesim dependencies are not installed.  This mirrors the design of
``tvsim_core.memory.ramulator``: the interface lives inside TVSim, while the
third-party engine is vendored under ``third_party/llmcompass/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import AreaConfig, to_llmcompass_device_config
from .llmcompass import LLMCompassAreaBackend


@dataclass(frozen=True)
class AreaBreakdown:
    """Per-die component breakdown returned by LLMCompass cost_model."""

    total: dict[str, float] = field(default_factory=dict)
    core: dict[str, float] = field(default_factory=dict)
    io: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AreaResult:
    """Complete area estimate for one process node / configuration."""

    compute_mm2: float
    io_mm2: float
    total_mm2: float
    process_node: str
    config: AreaConfig
    breakdown: AreaBreakdown
    peak_tops_int8: float | None = None
    perf_density_tops_per_mm2: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "compute_die_mm2": round(self.compute_mm2, 2),
            "io_die_mm2": round(self.io_mm2, 2),
            "total_die_mm2": round(self.total_mm2, 2),
            "process_node": self.process_node,
            "config": self.config.to_dict(),
            "core_breakdown": {k: round(v, 4) for k, v in self.breakdown.core.items()},
            "io_breakdown": {k: round(v, 4) for k, v in self.breakdown.io.items()},
            "peak_tops_int8": self.peak_tops_int8,
            "perf_density_tops_per_mm2": self.perf_density_tops_per_mm2,
        }


class AreaModel:
    """Estimate die area for a TVSim architecture using LLMCompass.

    Example:
        >>> from tvsim_core.area import AreaModel
        >>> model = AreaModel.from_paper_defaults()
        >>> result = model.estimate()
        >>> print(f"{result.total_mm2:.1f} mm²")
        141.4 mm²
    """

    def __init__(self, config: AreaConfig, backend: LLMCompassAreaBackend | None = None) -> None:
        self.config = config
        self._backend = backend or LLMCompassAreaBackend()

    @classmethod
    def from_paper_defaults(cls, process_node: str = "7nm") -> "AreaModel":
        """Return the area model for the manuscript Table~\\ref{tab:hw_default} config."""
        return cls(AreaConfig.paper_defaults(process_node=process_node))

    def estimate(self) -> AreaResult:
        """Run LLMCompass and return a structured area result."""
        device_cfg = to_llmcompass_device_config(self.config)
        compute_mm2, core_bk, total_bk = self._backend.compute_die_area(device_cfg)
        io_mm2, io_bk = self._backend.io_die_area(device_cfg)

        total_mac_per_cycle = (
            self.config.cores
            * self.config.core_array_height
            * self.config.core_array_width
            * self.config.core_array_mac_per_cycle
        )
        peak_tops_int8 = (
            total_mac_per_cycle * 2 * self.config.frequency_hz / 1e12
        )
        total_mm2 = compute_mm2 + io_mm2
        perf_density = peak_tops_int8 / total_mm2 if total_mm2 > 0 else None

        return AreaResult(
            compute_mm2=compute_mm2,
            io_mm2=io_mm2,
            total_mm2=total_mm2,
            process_node=self.config.process_node,
            config=self.config,
            breakdown=AreaBreakdown(total=total_bk, core=core_bk, io=io_bk),
            peak_tops_int8=round(peak_tops_int8, 3),
            perf_density_tops_per_mm2=round(perf_density, 5) if perf_density is not None else None,
        )

    def sensitivity_sweep(
        self,
        process_nodes: tuple[str, ...] = ("7nm", "6nm", "5nm"),
        array_dims: tuple[int, ...] = (32, 64, 128),
    ) -> list[dict[str, Any]]:
        """Sweep process node and systolic-array dimension for robustness."""
        rows: list[dict[str, Any]] = []
        for pn in process_nodes:
            for dim in array_dims:
                cfg = self.config.replace(
                    process_node=pn,
                    core_array_height=dim,
                    core_array_width=dim,
                )
                result = AreaModel(cfg, backend=self._backend).estimate()
                compute = round(result.compute_mm2, 2)
                io = round(result.io_mm2, 2)
                rows.append({
                    "process_node": pn,
                    "array_dim": f"{dim}x{dim}",
                    "compute_die_mm2": compute,
                    "io_die_mm2": io,
                    "total_mm2": round(compute + io, 2),
                })
        return rows


__all__ = [
    "AreaBreakdown",
    "AreaConfig",
    "AreaModel",
    "AreaResult",
    "LLMCompassAreaBackend",
    "to_llmcompass_device_config",
]
