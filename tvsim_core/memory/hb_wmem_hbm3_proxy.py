"""HBM3-based timing proxy for the HB-WMEM weight-memory tier.

This module provides an HBM3 Ramulator2 simulation configured with public
presets, wrapped as a TVSim memory backend. It is explicitly labeled as a
**proxy**: the timing is that of an HBM3 DRAM, not a proprietary HB-WMEM / HBF
ccommand model, and should only be used for sensitivity analysis and
bandwidth-latency bounds.
"""

from __future__ import annotations

from typing import Any

from tvsim_core.memory.ramulator import RamulatorMemory


def create_hbm3_proxy_simulation() -> Any:
    """Construct a public HBM3-6400 Ramulator2 simulation.

    Uses the ``HBM3_16Gb_8hi`` organization preset and ``HBM3_6400Mbps``
    timing preset. The resulting simulation is deterministic and has no
    host-facing functionality; it only serves as a timing proxy.
    """
    import ramulator

    frontend = ramulator.frontend.External(clock_ratio=1)
    dram = ramulator.dram.HBM3(
        org_preset="HBM3_16Gb_8hi",
        timing_preset="HBM3_6400Mbps",
    )
    controller = ramulator.controller.HBM34(
        dram=dram,
        scheduler=ramulator.scheduler.FRFCFS(),
        refresh_manager=ramulator.refresh_manager.AllBank(),
        row_policy=ramulator.row_policy.Open(),
        addr_mapper=ramulator.addr_mapper.RoBaRaCoCh(),
    )
    memory = ramulator.memory_system.GenericDRAM(
        clock_ratio=1,
        controllers=[controller],
        channel_mapper=ramulator.channel_mapper.CacheLineInterleave(),
    )
    return ramulator.Simulation(frontend, memory)


class HBM3ProxyBackend(RamulatorMemory):
    """Ramulator-driven HBM3 timing proxy for HB-WMEM.

    This backend is intentionally named ``proxy`` and reports
    ``technology == "HB-WMEM/HBM3-proxy"``. It does not claim to model a real
    HB-WMEM command interface; it only gives cycle-level timing bounds under
    the assumption that HB-WMEM timing is bounded by a 3D-stacked HBM3-class
    memory.
    """

    def __init__(
        self,
        name: str,
        simulation: Any,
        *,
        memory_cycle_ps: int,
        source_id: int = 0,
    ) -> None:
        super().__init__(
            name,
            simulation,
            memory_cycle_ps=memory_cycle_ps,
            source_id=source_id,
            technology="HB-WMEM/HBM3-proxy",
            proxy=True,
        )

    def snapshot(self) -> dict[str, Any]:
        base = super().snapshot()
        base["proxy_disclaimer"] = (
            "HBM3 timing proxy; not a command-level HB-WMEM / HBF model"
        )
        return base
