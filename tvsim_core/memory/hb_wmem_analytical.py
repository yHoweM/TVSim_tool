"""Public-parameter analytical model for the HB-WMEM weight-memory tier.

This backend treats HB-WMEM as a high-bandwidth, low-latency memory whose
service time is dominated by the transfer size and the published interface
bandwidth. It is *not* a cycle-accurate HBF command model; it is the default
analytical fallback used when no Ramulator HBM3 proxy is configured.
"""

from __future__ import annotations

from typing import Any

from tvsim_core.memory.bandwidth_modeled import BandwidthQueuedMemory


class HBWMEMAnalyticalBackend(BandwidthQueuedMemory):
    """Analytical HB-WMEM backend with public parameters.

    The backend uses a bandwidth-saturated FIFO service model: each request
    consumes ``ceil(size_bytes / bandwidth_bytes_per_ps)`` picoseconds, with a
    floor of ``latency_ps``. Requests are serviced sequentially, which models
    a single logical HB-WMEM channel seen by one dispatcher stream. For a
    multi-channel 3D stack the bandwidth parameter should be the aggregate
    sustained bandwidth.

    Parameters
    ----------
    name:
        Event-kernel component name.
    latency_ps:
        Fixed latency floor per request (picoseconds).
    bandwidth_bytes_per_ps:
        Sustained HB-WMEM bandwidth in bytes per picosecond.
    max_outstanding:
        Maximum queued requests before backpressure.
    capacity_gb:
        Total HB-WMEM capacity in gigabytes (public spec).
    layers:
        Number of 3D memory layers (public spec).
    layer_gb:
        Capacity per layer in gigabytes (public spec).
    technology:
        Human-readable label for reports and provenance.
    """

    def __init__(
        self,
        name: str,
        latency_ps: int,
        bandwidth_bytes_per_ps: float,
        max_outstanding: int = 4096,
        *,
        capacity_gb: int | None = None,
        layers: int | None = None,
        layer_gb: int | None = None,
        technology: str = "HB-WMEM/analytical",
    ) -> None:
        super().__init__(
            name,
            latency_ps,
            bandwidth_bytes_per_ps,
            max_outstanding=max_outstanding,
        )
        self.technology = technology
        self.proxy = False
        self.capacity_gb = capacity_gb
        self.layers = layers
        self.layer_gb = layer_gb

    def snapshot(self) -> dict[str, Any]:
        base = super().snapshot()
        base.update(
            {
                "technology": self.technology,
                "proxy": self.proxy,
                "capacity_gb": self.capacity_gb,
                "layers": self.layers,
                "layer_gb": self.layer_gb,
            }
        )
        return base
