"""
LLMCompass bridge for JSA simulator.

This module maps the JSA hardware.json (paper-facing digital-array abstraction)
to a Princeton LLMCompass Device object, and provides thin wrappers around
LLMCompass op models (Matmul, Softmax, LayerNorm, GeLU) so that the JSA
simulator can optionally call validated op-level cycle estimators.

Dependencies (only needed when actually calling LLMCompass):
    - scalesim
    - torch
    - numpy
    - pandas

The bridge is intentionally separate from the core simulator so that JSA
simulation can run without LLMCompass installed.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Path setup: make the bundled LLMCompass importable as if it were run from
# its own root.  LLMCompass uses absolute-style imports such as
# `from utils import size` and `from hardware_model.device import Device`.
# ---------------------------------------------------------------------------
LLMCOMPASS_ROOT = Path(__file__).parent / "LLMCompass"
if str(LLMCOMPASS_ROOT) not in sys.path:
    sys.path.insert(0, str(LLMCOMPASS_ROOT))


class LLMCompassBridge:
    """Build a LLMCompass Device from JSA hardware.json and run op models."""

    def __init__(self, hardware_json_path: str):
        with open(hardware_json_path, "r") as f:
            self.hw = json.load(f)

        self.compute_cfg = self.hw["compute"]
        self.memory_cfg = self.hw["memory"]

        # Lazy imports so the bridge can be inspected without torch/scalesim.
        self._lazy_imports_done = False
        self.device = None

    def _ensure_imports(self):
        if self._lazy_imports_done:
            return

        # These modules live under LLMCOMPASS_ROOT because we added it to sys.path.
        from hardware_model.compute_module import ComputeModule, Core
        from hardware_model.compute_module import VectorUnit, SystolicArray, Overhead
        from hardware_model.device import Device
        from hardware_model.io_module import IOModule
        from hardware_model.memory_module import MemoryModule
        from software_model.utils import DataType

        self.ComputeModule = ComputeModule
        self.Core = Core
        self.VectorUnit = VectorUnit
        self.SystolicArray = SystolicArray
        self.Overhead = Overhead
        self.Device = Device
        self.IOModule = IOModule
        self.MemoryModule = MemoryModule
        self.DataType = DataType

        self._lazy_imports_done = True

    def _dtype(self, name: str = "int8") -> "DataType":
        """Map JSA dtype names to LLMCompass DataType objects."""
        self._ensure_imports()
        dtype_map = {
            "int8": self.DataType("int8", 1),
            "fp16": self.DataType("fp16", 2),
            "bf16": self.DataType("bf16", 2),
            "fp32": self.DataType("fp32", 4),
        }
        return dtype_map.get(name, dtype_map["int8"])

    def _build_device(self) -> "Device":
        """Construct a LLMCompass Device equivalent to JSA hardware.json."""
        self._ensure_imports()

        c = self.compute_cfg
        m = self.memory_cfg

        clusters = c["clusters"]
        snpus_per_cluster = c["snpus_per_cluster"]
        core_count = clusters * snpus_per_cluster

        # Systolic array geometry from the optional block; fall back to a
        # 64x64 array if absent.  macs_per_cycle per PE is fixed at 1 for
        # LLMCompass's SCALE-Sim model.
        systolic = c.get("systolic_array", {})
        array_h = systolic.get("array_height", 64)
        array_w = systolic.get("array_width", 64)
        word_size = systolic.get("word_size", 1)
        output_word_size = systolic.get("output_word_size", 4)

        # macs_per_cim_per_cycle in JSA is the *effective* throughput of all
        # sub-arrays in one SNPU.  We distribute it across the declared number
        # of sub-arrays.
        sub_arrays = c.get("cim_macros_per_snpu", 8)
        macs_per_subarray = c.get("macs_per_cim_per_cycle", 512)

        vector_unit = self.VectorUnit(
            total_vector_flops_per_cycle=2048 // 8,  # placeholder; overridden below
            word_size=2,
            flops_per_exp=8,
            vector_width=32,
            vector_count=4,
            data_type=self._dtype("fp16"),
        )

        # Override flops_per_cycle to match JSA vector datapath.
        # JSA: 8 SNPU * 2048-bit VLEN @ 1 GHz => 16,384 bits/cycle.
        # LLMCompass vector_unit.flops_per_cycle = ceil(total_vector_flops_per_cycle
        # / vector_width / vector_count).  We set it so the product matches.
        vector_unit.total_vector_flops_per_cycle = (
            core_count * c["vector_units"]["vlen_bits"] // 8
        )
        vector_unit.flops_per_cycle = max(
            1,
            vector_unit.total_vector_flops_per_cycle
            // vector_unit.vector_width
            // vector_unit.vector_count,
        )

        systolic_array = self.SystolicArray(
            array_height=array_h,
            array_width=array_w,
            mac_per_cycle=1,
            input_word_size=word_size,
            output_word_size=output_word_size,
        )

        core = self.Core(
            vector_unit=vector_unit,
            systolic_array=systolic_array,
            systolic_array_count=sub_arrays,
            SRAM_size=m["dcim_local_sram"]["kb_per_snpu"] * 1024,
        )

        # L2 = Global SRAM.
        l2_size = m["global_sram"]["capacity_mb"] * 1024 * 1024
        l2_bw_per_cycle = int(
            m["global_sram"]["peak_bw_gbs"] * 1e9 / c["clock_hz"]
        )

        overhead = self.Overhead(
            matmul=0.0, softmax=0.0, layernorm=0.0, gelu=0.0
        )

        compute_module = self.ComputeModule(
            core=core,
            core_count=core_count,
            clock_freq=c["clock_hz"],
            l2_size=l2_size,
            l2_bandwidth_per_cycle=l2_bw_per_cycle,
            overhead=overhead,
        )

        # Off-chip memory bandwidth = HBF sequential read (the dominant path).
        io_bw = m["hbf"]["seq_read_bw_gbs_per_layer"] * m["hbf"]["layers"] * 1e9
        io_module = self.IOModule(bandwidth=io_bw, latency=1e-6)

        memory_module = self.MemoryModule(
            memory_capacity=m["hbf"]["capacity_gb_per_layer"]
            * m["hbf"]["layers"]
            * 1e9
        )

        self.device = self.Device(compute_module, io_module, memory_module)
        return self.device

    def get_device(self) -> "Device":
        if self.device is None:
            self._build_device()
        return self.device

    # -----------------------------------------------------------------------
    # Op-level wrappers
    # -----------------------------------------------------------------------

    def matmul_cycles(self, M: int, N: int, K: int, dtype: str = "int8") -> int:
        """Return cycles for a single Matmul via LLMCompass + SCALE-Sim."""
        self._ensure_imports()
        from software_model.matmul import Matmul
        from software_model.utils import Tensor

        device = self.get_device()
        dt = self._dtype(dtype)
        matmul = Matmul(dt)
        matmul(Tensor([M, K], dt), Tensor([K, N], dt))
        latency = matmul.compile_and_simulate(device, compile_mode="heuristic-GPU")
        return int(round(latency * device.compute_module.clock_freq))

    def softmax_cycles(
        self, M: int, N: int, dtype: str = "fp16"
    ) -> int:
        """Return cycles for Softmax via LLMCompass."""
        self._ensure_imports()
        from software_model.softmax import Softmax
        from software_model.utils import Tensor

        device = self.get_device()
        dt = self._dtype(dtype)
        softmax = Softmax(dt)
        softmax(Tensor([M, N], dt))
        latency = softmax.compile_and_simulate(device)
        return int(round(latency * device.compute_module.clock_freq))

    def layernorm_cycles(
        self, M: int, N: int, dtype: str = "fp16"
    ) -> Optional[int]:
        """Return cycles for LayerNorm via LLMCompass.

        NOTE: LLMCompass's LayerNorm compile_and_simulate currently has an
        internal tiling bug for some (M, N).  We catch failures and return
        None so callers can fall back to the native vector model.
        """
        self._ensure_imports()
        from software_model.layernorm import LayerNorm
        from software_model.utils import Tensor

        try:
            device = self.get_device()
            dt = self._dtype(dtype)
            ln = LayerNorm(dt)
            ln(Tensor([M, N], dt))
            latency = ln.compile_and_simulate(device, compile_mode="inference")
            return int(round(latency * device.compute_module.clock_freq))
        except Exception:
            return None

    def roofline_matmul_cycles(
        self, M: int, N: int, K: int, dtype: str = "int8"
    ) -> int:
        """Fast roofline Matmul estimate (no SCALE-Sim search)."""
        self._ensure_imports()
        from software_model.matmul import Matmul
        from software_model.utils import Tensor

        device = self.get_device()
        dt = self._dtype(dtype)
        matmul = Matmul(dt)
        matmul(Tensor([M, K], dt), Tensor([K, N], dt))
        latency = matmul.roofline_model(device)
        return int(round(latency * device.compute_module.clock_freq))


def _demo():
    """Quick sanity demo.  Requires torch + scalesim."""
    bridge = LLMCompassBridge(
        Path(__file__).parent.parent / "hardware.json"
    )
    print("LLMCompass device built for JSA hardware.")

    # Roofline estimate for a small Matmul (fast, no SCALE-Sim search).
    cycles = bridge.roofline_matmul_cycles(M=1024, N=1024, K=1024, dtype="int8")
    print(f"Roofline Matmul 1024x1024x1024 int8: {cycles:,} cycles")


if __name__ == "__main__":
    _demo()
