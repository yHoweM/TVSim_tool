"""HBM3 multi-stack baseline memory for the paired LLM-serving comparison.

Physical contract (tvsim_core/inputs/hardware_config/gpu_hbm3_baseline.json):
- 4 HBM3 stacks x 16 GB = 64 GB, capacity-matched to the 3D-DRAM stack;
- 819.2 GB/s per stack (6.4 Gbps/pin x 1024 pins / 8), 3276.8 GB/s
  aggregate — 5x below the 3D-DRAM stack, the paired comparison's core
  variable;
- native Ramulator2 presets (``HBM3_16Gb_8hi`` org + ``HBM3_6400Mbps``
  timing), FRFCFS scheduler, per-bank refresh (same controller
  construction as the P2' HBM3 reference in
  model_validation/runners/run_dram3d_backend_validation.py).

One Ramulator2 simulation per stack; 32 controllers per stack model the
32 32-bit pseudo-channels behind the 1024 pins (32 x 25.6 GB/s =
819.2 GB/s by construction; measured service rate is validated against
spec in model_validation/runners/run_hbm3_stack_check.py).  Stacks are
wrapped with the same DMA burst splitting as the 3D-DRAM dies and routed
by the same flat 4 x 16 GiB address contract (TieredDRAM3DMemory), so the
LLM dispatcher's weight (stack 0) / KV (stack 2) placement is
bit-identical to the 3D run — only the memory system differs (paired).

Note on granularity: HBM3's 32 B transaction (32-bit pseudo-channel x
BL8) makes command-level simulation ~64x more transaction-dense than the
3D-DRAM backend (2048 B); the full-model wall-clock projection is
recorded in process/p11_fullmodel_stream.md.
"""

from __future__ import annotations

from tvsim_core.memory.dma import DMAEngine
from tvsim_core.memory.dram3d import TieredDRAM3DMemory
from tvsim_core.memory.interface import MemoryPort
from tvsim_core.memory.ramulator import RamulatorMemory

HBM3_STACKS = 4
HBM3_STACK_CAPACITY_BYTES = 16 * 1024**3
# 1024 pins per stack / 32-bit pseudo-channels = 32 controllers;
# per-controller peak = 32 bit x 6.4 Gbps / 8 = 25.6 GB/s.
HBM3_CHANNELS_PER_STACK = 32


def create_hbm3_stack_simulation(
    channels_per_stack: int = HBM3_CHANNELS_PER_STACK,
):
    """One Ramulator2 simulation for a single HBM3 stack (16 GB)."""
    import ramulator

    frontend = ramulator.frontend.External(clock_ratio=1)
    dram = ramulator.dram.HBM3(
        org_preset="HBM3_16Gb_8hi",
        timing_preset="HBM3_6400Mbps",
    )
    controllers = [
        ramulator.controller.HBM34(
            dram=dram,
            scheduler=ramulator.scheduler.FRFCFS(),
            refresh_manager=ramulator.refresh_manager.HBM34PerBankRefresh(),
            row_policy=ramulator.row_policy.Open(),
            addr_mapper=ramulator.addr_mapper.RoBaRaCoCh(),
        )
        for _ in range(channels_per_stack)
    ]
    memory = ramulator.memory_system.GenericDRAM(
        clock_ratio=1,
        controllers=controllers,
        channel_mapper=ramulator.channel_mapper.CacheLineInterleave(),
    )
    return ramulator.Simulation(frontend, memory)


def create_tiered_hbm3(
    name: str = "hbm3",
    *,
    stacks: int = HBM3_STACKS,
    channels_per_stack: int = HBM3_CHANNELS_PER_STACK,
    stack_capacity_bytes: int = HBM3_STACK_CAPACITY_BYTES,
    retain_history: bool = True,
    max_outstanding: int | None = None,
) -> TieredDRAM3DMemory:
    """Build the 4-stack HBM3 baseline with the 3D-DRAM address contract.

    Reuses :class:`TieredDRAM3DMemory` for flat address routing
    (stack = address // 16 GiB) so the LLM dispatcher's placement map is
    unchanged.  No thermal tiering: tier_scales are fixed at 1.0 (the
    baseline has no stacked-thermal story).
    """
    backends: list[MemoryPort] = []
    for index in range(stacks):
        simulation = create_hbm3_stack_simulation(channels_per_stack)
        ram = RamulatorMemory(
            f"{name}.stack{index}",
            simulation,
            # HBM3 uses half-CK ticks (tick_multiplier=2): align the kernel
            # clock to the sim's own tCK (0.312 ns) — P2''-cal clock fix.
            memory_cycle_ps=int(round(simulation.tCK_ns * 1000)),
            # source_id indexes Ramulator2's per-source stats vectors, sized
            # for the external frontend's single source; nonzero ids write
            # out of bounds (heap corruption at teardown, same constraint
            # as dram3d.py).
            source_id=0,
            technology="HBM3",
            retain_history=retain_history,
        )
        backends.append(
            DMAEngine(
                f"{name}.stack{index}_dma",
                ram,
                simulation.transaction_bytes,
                max_outstanding=max_outstanding,
            )
        )
    return TieredDRAM3DMemory(
        name,
        backends,
        die_capacity_bytes=stack_capacity_bytes,
        tier_scales=tuple(1.0 for _ in range(stacks)),
    )
