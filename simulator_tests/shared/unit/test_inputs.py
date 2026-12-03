"""Tests for the unified TVSim input configuration loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from tvsim_core.inputs import (
    AIWorkloadConfig,
    HardwareConfig,
    load_ai_workload_config,
    load_hardware_config,
    list_ai_workload_configs,
    list_hardware_configs,
)


# ---------------------------------------------------------------------------
# Hardware configs
# ---------------------------------------------------------------------------

def test_list_hardware_configs() -> None:
    configs = list_hardware_configs()
    assert "modeled_asic_2d" in configs
    assert "modeled_asic_3d" in configs
    assert "rtx6000d" in configs


@pytest.mark.parametrize("name", list_hardware_configs())
def test_all_hardware_configs_load(name: str) -> None:
    hw = load_hardware_config(name)
    assert isinstance(hw, HardwareConfig)
    assert hw.cores > 0
    assert hw.array_rows > 0
    assert hw.array_cols > 0
    assert hw.clock_hz > 0


def test_modeled_asic_3d_values() -> None:
    hw = load_hardware_config("modeled_asic_3d")
    assert hw.profile_name == "modeled_asic_3d"
    assert hw.cores == 8
    assert hw.array_rows == 64
    assert hw.array_cols == 64
    assert hw.on_chip_sram_total_mb == 40
    assert hw.local_sram_kb == 128
    assert hw.local_sram_banks == 4
    assert hw.local_sram_interleave_bytes == 16384
    assert hw.local_sram_read_bandwidth_gbs_per_core == 256
    assert hw.cluster_weight_buffer_count == 2
    assert hw.cluster_weight_buffer_capacity_kb_each == 512
    assert hw.cluster_weight_buffer_banks_each == 4
    assert hw.cluster_weight_buffer_capacity_bytes == 2 * 512 * 1024
    assert hw.cluster_weight_buffer_banks == 8
    assert hw.cluster_weight_buffer_read_bandwidth_gbs_each == 256
    assert hw.cluster_weight_buffer_vertical_write_bandwidth_gbs_each == 200
    assert hw.global_sram_mb == 38
    assert hw.global_sram_logical_groups == (
        "activation",
        "output",
        "kv_cache",
        "workspace",
    )
    assert hw.global_sram_physical_subbanks == 32
    assert hw.total_mac_per_cycle == 32768
    assert hw.memory_backend("lpddr5").backend == "fixed"
    lpddr = hw.memory_backend("lpddr5")
    assert lpddr.channels == 8
    assert lpddr.channel_width_bits == 8
    assert lpddr.logical_regions == (
        "activation",
        "output",
        "kv_cache",
        "workspace",
    )
    hb_wmem = hw.memory_backend("hb_wmem")
    assert hb_wmem.proxy is True
    assert hb_wmem.logical_channels == 1
    assert hb_wmem.capacity_gb_per_channel == 35
    assert hb_wmem.read_bandwidth_gbs_per_channel == 100
    assert hb_wmem.bandwidth_gbs == 100
    assert hb_wmem.read_bandwidth_gbs == 100
    assert hb_wmem.write_bandwidth_gbs is None
    assert hb_wmem.bandwidth_semantics == "aggregate_sequential_read"
    assert hb_wmem.write_path == "offline_model_loading"
    assert hb_wmem.read_mostly is True
    assert hb_wmem.ping_pong is False
    assert hw.energy.memory_pj_per_byte["hb_wmem_read"] == 64.0


def test_modeled_asic_3d_to_wan_execution_config() -> None:
    from tvsim_core.dispatch.dispatcher import WanExecutionConfig

    hw = load_hardware_config("modeled_asic_3d")
    exec_cfg = hw.to_wan_execution_config()
    assert isinstance(exec_cfg, WanExecutionConfig)
    assert exec_cfg.tile_m == 64
    assert exec_cfg.tile_n == 64
    assert exec_cfg.tile_k == 64
    assert exec_cfg.cycle_ps == 1000
    assert exec_cfg.sram_capacity_bytes == 38 * 1024 * 1024
    assert exec_cfg.local_sram_capacity_bytes == 128 * 1024
    assert exec_cfg.local_sram_banks == 4
    assert exec_cfg.local_sram_interleave_bytes == 16384


def test_rtx6000d_is_gpu_reference() -> None:
    hw = load_hardware_config("rtx6000d")
    assert hw.profile_name == "rtx6000d"
    assert hw.cores == 156  # SM count (RTX 6000D Blackwell)
    assert hw.clock_hz == pytest.approx(2.43e9, rel=1e-6)
    assert hw.global_sram_mb == 128  # L2 cache (TechPowerUp)


# ---------------------------------------------------------------------------
# AI workload configs
# ---------------------------------------------------------------------------

def test_list_ai_workload_configs() -> None:
    configs = list_ai_workload_configs()
    assert "wan21_1_3b_480p" in configs
    assert "wan21_14b_480p" in configs
    assert "tiny_dit" in configs


@pytest.mark.parametrize("name", list_ai_workload_configs())
def test_all_ai_workload_configs_load(name: str) -> None:
    wl = load_ai_workload_config(name)
    assert isinstance(wl, AIWorkloadConfig)
    if wl.model.get("family") == "dense_llm":
        assert int(wl.model["hidden_size"]) > 0
        assert int(wl.model["num_hidden_layers"]) > 0
    else:
        assert wl.visual_tokens > 0
        assert wl.hidden_dim > 0


def test_wan_1_3b_profile() -> None:
    wl = load_ai_workload_config("wan21_1_3b_480p")
    wan = wl.to_wan_config()
    assert wan.model_name == "Wan2.1-T2V-1.3B"
    assert wan.visual_tokens == 32760
    assert wan.hidden == 1536
    assert wan.heads == 12
    assert wan.head_dim == 128
    assert wan.ffn_hidden == 8960
    assert wan.blocks == 30
    assert wan.dtype == "bf16"
    assert wl.attention.backend == "sageattn2pp"
    assert wl.precision.gemm_compute == "int8"
    assert wl.precision.weight_storage == "bf16"
    assert wl.precision.kv_cache == "int8"


def test_wan_14b_bf16_profile() -> None:
    wl = load_ai_workload_config("wan21_14b_480p")
    wan = wl.to_wan_config()
    assert wan.model_name == "Wan2.1-T2V-14B"
    assert wan.hidden == 5120
    assert wan.heads == 40
    assert wan.ffn_hidden == 13824
    assert wan.blocks == 40
    assert wan.visual_tokens == 32760
    assert wan.gemm_compute_dtype == "int8"
    assert wan.dtype == "bf16"


def test_tiny_dit_profile() -> None:
    wl = load_ai_workload_config("tiny_dit")
    tiny = wl.to_tiny_dit_config()
    assert tiny.tokens == 8
    assert tiny.hidden == 16
    assert tiny.heads == 2
    assert tiny.blocks == 1
    assert tiny.tile_m == 8
    assert tiny.schedule_pattern == "WHM"


def test_tiny_dit_needs_hardware_for_config() -> None:
    # If we strip the embedded hardware section, a HardwareConfig is required.
    wl = load_ai_workload_config("tiny_dit")
    raw = dict(wl.raw)
    raw.pop("hardware")
    wl_no_hw = AIWorkloadConfig.from_dict(raw)
    with pytest.raises(ValueError, match="needs a hardware section or a HardwareConfig"):
        wl_no_hw.to_tiny_dit_config()


def test_tiny_dit_can_use_external_hardware() -> None:
    wl = load_ai_workload_config("tiny_dit")
    raw = dict(wl.raw)
    raw.pop("hardware")
    wl_no_hw = AIWorkloadConfig.from_dict(raw)
    hw = load_hardware_config("modeled_asic_3d")
    tiny = wl_no_hw.to_tiny_dit_config(hardware=hw)
    assert tiny.tile_m == hw.array_rows
    assert tiny.cycle_ps == 1000


def test_wan_config_rejects_tiny_profile() -> None:
    wl = load_ai_workload_config("tiny_dit")
    with pytest.raises(ValueError, match="not a Wan workload"):
        wl.to_wan_config()


def test_workload_bytes_per_elem_lookup() -> None:
    wl = load_ai_workload_config("wan21_14b_480p")
    assert wl.precision.bytes_for("int8") == 1
    assert wl.precision.bytes_for("bf16") == 2


def test_load_wan_by_input_profile_name() -> None:
    """``load_wan`` resolves bare profile names under ``tvsim_core/inputs/AIworkload_config``."""
    from tvsim_core.ir_generator.wan import load_wan

    wan = load_wan("wan21_1_3b_480p")
    assert wan.model_name == "Wan2.1-T2V-1.3B"
    assert wan.hidden == 1536


def test_load_tiny_dit_by_input_profile_name() -> None:
    """``load_tiny_dit`` resolves bare profile names under ``tvsim_core/inputs/AIworkload_config``."""
    from tvsim_core.ir_generator.tiny_dit import load_tiny_dit

    tiny = load_tiny_dit("tiny_dit")
    assert tiny.tokens == 8
    assert tiny.schedule_pattern == "WHM"


def test_jsa_workload_drives_execution_precision_and_attention() -> None:
    from tvsim_core.dispatch.dispatcher import WanExecutionConfig

    execution = WanExecutionConfig.from_workload_and_hardware(
        "wan21_14b_480p",
        hardware="modeled_asic_3d",
    )
    assert execution.attention_mode == "fused_tiled"
    assert execution.gemm_compute_dtype == "int8"
    assert execution.gemm_element_bytes == 1
    assert execution.static_weight_element_bytes == 2
    assert execution.norm_residual_dtype == "bf16"
    assert execution.kv_cache_dtype == "int8"
    assert execution.lpddr5_capacity_bytes == 32_000_000_000


def test_named_tiny_dit_profile_matches_test_fixture() -> None:
    """The named tiny_dit input matches the independently stored test fixture."""
    from pathlib import Path
    from tvsim_core.ir_generator.tiny_dit import load_tiny_dit

    root = Path(__file__).parents[3]
    fixture_config = load_tiny_dit(root / "simulator_tests/tvsim1_wan/fixtures/tiny_dit.json")
    named_config = load_tiny_dit("tiny_dit")
    assert fixture_config == named_config
