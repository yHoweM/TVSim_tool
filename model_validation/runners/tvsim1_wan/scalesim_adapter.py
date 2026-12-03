#!/usr/bin/env python3
"""Run one GEMM through the installed SCALE-Sim v2.0.2 API."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile


def native_cycles(hw, m: int, n: int, k: int, dtype: str) -> int:
    return max(1, math.ceil((2 * m * n * k) / hw.tensor_ops_per_cycle(dtype)))


def run_scalesim_direct(
    m: int,
    n: int,
    k: int,
    array_h: int,
    array_w: int,
    *,
    dataflow: str = "os",
    sram_kb: int = 1024,
    bandwidth: int = 100,
) -> int:
    """Return SCALE-Sim cycles for a one-layer GEMM topology.

    The installed API accepts config/topology paths only; custom layout belongs
    in the config and must not be passed as a constructor keyword.
    """
    if min(m, n, k, array_h, array_w, sram_kb, bandwidth) <= 0:
        raise ValueError("GEMM and architecture dimensions must be positive")
    if dataflow not in {"os", "ws", "is"}:
        raise ValueError("dataflow must be os, ws, or is")

    from scalesim.scale_sim import scalesim

    with tempfile.TemporaryDirectory(prefix="tvsim-scalesim-") as directory:
        root = Path(directory)
        topology = root / "topology.csv"
        config = root / "config.cfg"
        topology.write_text(
            f"Layer, M, N, K\nmatmul, {m}, {n}, {k},\n",
            encoding="utf-8",
        )
        config.write_text(
            "\n".join(
                [
                    "[general]",
                    "run_name = tvsim_single_op",
                    "",
                    "[run_presets]",
                    "InterfaceBandwidth = CALC",
                    "UseRamulatorTrace = False",
                    "",
                    "[architecture_presets]",
                    f"ArrayHeight: {array_h}",
                    f"ArrayWidth: {array_w}",
                    f"IfmapSramSzkB: {sram_kb}",
                    f"FilterSramSzkB: {sram_kb}",
                    f"OfmapSramSzkB: {sram_kb}",
                    "IfmapOffset: 0",
                    "FilterOffset: 10000000",
                    "OfmapOffset: 20000000",
                    f"Dataflow: {dataflow}",
                    f"Bandwidth: {bandwidth}",
                    "ReadRequestBuffer: 60",
                    "WriteRequestBuffer: 60",
                    "MemoryBanks: 1",
                    "",
                    "[layout]",
                    "IfmapCustomLayout: False",
                    "FilterCustomLayout: False",
                    "IfmapSRAMBankBandwidth: 10",
                    "IfmapSRAMBankNum: 10",
                    "IfmapSRAMBankPort: 2",
                    "FilterSRAMBankBandwidth: 10",
                    "FilterSRAMBankNum: 10",
                    "FilterSRAMBankPort: 2",
                    "",
                    "[sparsity]",
                    "SparsitySupport: False",
                    "SparseRep: None",
                    "OptimizedMapping: False",
                    "BlockSize: 4",
                    "RandomNumberGeneratorSeed: 40",
                ]
            ),
            encoding="utf-8",
        )
        simulator = scalesim(
            save_disk_space=True,
            verbose=False,
            config=str(config),
            topology=str(topology),
            input_type_gemm=True,
        )
        simulator.run_scale(top_path=str(root / "outputs"))
        # SCALE-Sim 3.0.0's public get_total_cycles() accidentally indexes the
        # bound method instead of calling it. Read the same report item through
        # the documented per-layer report method until upstream fixes it.
        return sum(
            int(layer.get_compute_report_items()[0])
            for layer in simulator.runner.single_layer_sim_object_list
        )


if __name__ == "__main__":
    print(run_scalesim_direct(64, 64, 64, 16, 16))
