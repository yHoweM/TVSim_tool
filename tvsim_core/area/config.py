"""Architecture configuration for TVSim die-area estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AreaConfig:
    """Clean-room architecture parameters consumed by the area model.

    These values map 1-to-1 to the paper-facing hardware configuration.
    """

    cores: int
    core_array_height: int
    core_array_width: int
    core_array_mac_per_cycle: int
    core_local_sram_kb: int
    global_sram_mb: int
    global_sram_bw_per_cycle_byte: int
    memory_capacity_gb: int
    process_node: str
    frequency_hz: float = 1e9
    core_vector_width: int = 64
    core_vector_flop_per_cycle: int = 64
    core_vector_data_type: str = "fp16"
    # Explicit physical ALU count for the vector unit (PD profiles): when
    # set, the LLMCompass vector area is priced from this many FP32 FMA
    # units instead of the legacy int32_count=vector_width convention.
    core_vector_fp32_count: int | None = None
    core_register_files: int = 1
    core_registers: int = 512
    core_register_bitwidth: int = 32
    core_register_ports: int = 4
    memory_protocol: str = "HBM2e"
    memory_channel_physical_count: int = 1
    memory_channel_active_count: int = 1
    pin_count_per_channel: int = 1024
    bandwidth_per_pin_bit: float = 3.2e9

    def replace(self, **kwargs: Any) -> "AreaConfig":
        """Return a copy with selected fields replaced."""
        return self.__class__(**{**self.__dict__, **kwargs})

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def paper_defaults(cls, process_node: str = "7nm") -> "AreaConfig":
        """Return the manuscript Table~\\ref{tab:hw_default} configuration.

        8 cores, 64×64 systolic array per core, 128 KiB local SRAM, 38 MiB
        global SRAM, and 35 GB HB-WMEM capacity.
        """
        return cls(
            cores=8,
            core_array_height=64,
            core_array_width=64,
            core_array_mac_per_cycle=1,
            core_local_sram_kb=128,
            global_sram_mb=38,
            global_sram_bw_per_cycle_byte=1000,
            memory_capacity_gb=35,
            process_node=process_node,
            core_vector_width=128,
            core_vector_flop_per_cycle=32,
            core_registers=32,
        )

def to_llmcompass_device_config(cfg: AreaConfig) -> dict[str, Any]:
    """Map an ``AreaConfig`` to a LLMCompass device config dict.

    LLMCompass's cost_model only models fp16/fp32/fp64 systolic-array area; we
    use fp16 as a conservative over-estimate when the target precision includes
    INT8.
    """
    return {
        "name": "TVSim-modeled-ASIC",
        "device_count": 1,
        "interconnect": {
            "link": {"name": "PCIe4"},
            "link_count_per_device": 16,
            "topology": "single",
        },
        "device": {
            "frequency_Hz": cfg.frequency_hz,
            "compute_chiplet_count": 1,
            "compute_chiplet": {
                "physical_core_count": cfg.cores,
                "core_count": cfg.cores,
                "process_node": cfg.process_node,
                "core": {
                    "sublane_count": 1,
                    "systolic_array": {
                        "array_width": cfg.core_array_width,
                        "array_height": cfg.core_array_height,
                        "data_type": "fp16",
                        "mac_per_cycle": cfg.core_array_mac_per_cycle,
                    },
                    "vector_unit": {
                        "vector_width": cfg.core_vector_width,
                        "flop_per_cycle": cfg.core_vector_flop_per_cycle,
                        "data_type": cfg.core_vector_data_type,
                        # LLMCompass prices vector ALU area from per-dtype ALU
                        # counts; the legacy mapping charged int32_count =
                        # vector_width.  PD profiles pass the physical FP32
                        # FMA count explicitly.
                        "int32_count": (
                            cfg.core_vector_width
                            if cfg.core_vector_fp32_count is None
                            else 0
                        ),
                        "fp16_count": 0,
                        "fp32_count": (
                            0
                            if cfg.core_vector_fp32_count is None
                            else cfg.core_vector_fp32_count
                        ),
                        "fp64_count": 0,
                    },
                    "register_file": {
                        "num_reg_files": cfg.core_register_files,
                        "num_registers": cfg.core_registers,
                        "register_bitwidth": cfg.core_register_bitwidth,
                        "num_rdwr_ports": cfg.core_register_ports,
                    },
                    "SRAM_KB": cfg.core_local_sram_kb,
                },
            },
            "memory_protocol": cfg.memory_protocol,
            "io": {
                "process_node": cfg.process_node,
                "global_buffer_MB": cfg.global_sram_mb,
                "physical_global_buffer_MB": cfg.global_sram_mb,
                "global_buffer_bandwidth_per_cycle_byte": cfg.global_sram_bw_per_cycle_byte,
                "memory_channel_physical_count": cfg.memory_channel_physical_count,
                "memory_channel_active_count": cfg.memory_channel_active_count,
                "pin_count_per_channel": cfg.pin_count_per_channel,
                "bandwidth_per_pin_bit": cfg.bandwidth_per_pin_bit,
            },
            "memory": {"total_capacity_GB": cfg.memory_capacity_gb},
        },
    }
