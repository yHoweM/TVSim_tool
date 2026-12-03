from __future__ import annotations

import math

import pytest

from third_party.hotspot.generate_configs import (
    die_side_m,
    hb_resistivity,
    logic_area_fractions,
    render_flp_logic,
    render_hotspot_config,
    render_lcf,
    render_ptrace,
    stack_block_names,
    write_stack_configs,
)
from tvsim_core.energy.thermal import ThermalRCConfig


def test_config_generation_deterministic(tmp_path) -> None:
    a = write_stack_configs(tmp_path / "a")
    b = write_stack_configs(tmp_path / "b")
    assert sorted(a.files) == sorted(b.files)
    for name in a.files:
        assert a.files[name].read_bytes() == b.files[name].read_bytes()


def test_lcf_layer_count_and_pairing() -> None:
    thermal = ThermalRCConfig()
    lcf = render_lcf(thermal)
    # 4 DRAM dies + 4 HB interfaces + 1 logic die = 9 layers.
    for layer_no in range(9):
        assert f"\n{layer_no}\n" in lcf
    # Silicon resistivity must be exactly 1/k of the 1D model parameters.
    assert f"{1.0 / 148.0:.8e}" in lcf
    # HB resistivity reproduces the lumped 1e-3 K/W over the footprint.
    assert f"{hb_resistivity(thermal):.8e}" in lcf
    expected_k = 3.0e-6 / (1e-3 * 480e-6)  # 6.25 W/mK
    assert hb_resistivity(thermal) == pytest.approx(1.0 / expected_k)


def test_lcf_order_top_die_first() -> None:
    """Layer 0 must be the top DRAM die (farthest from the cold plate)."""
    lcf = render_lcf(ThermalRCConfig())
    die3_pos = lcf.index("DRAM die3")
    logic_pos = lcf.index("logic die")
    assert die3_pos < logic_pos


def test_convection_resistance_paired() -> None:
    thermal = ThermalRCConfig()
    config = render_hotspot_config(thermal)
    r_convec = 1.0 / (thermal.htc_w_per_m2k * thermal.stack_area_m2)
    assert f"-r_convec			{r_convec:.8f}" in config
    # Ambient = coolant temperature in kelvin.
    assert f"-ambient			{thermal.coolant_temp_c + 273.15:.2f}" in config
    # TIM thickness/conductivity land in the interface-material slots.
    assert f"-t_interface			{thermal.tim_thickness_um * 1e-6:.6e}" in config
    assert f"-k_interface			{thermal.tim_k_w_per_mk:.1f}" in config


def test_logic_floorplan_areas() -> None:
    side = die_side_m(480.0)
    flp = render_flp_logic(side)
    total = 0.0
    for line in flp.strip().splitlines():
        name, width, height, leftx, bottomy = line.split("\t")
        assert float(leftx) == 0.0 and float(bottomy) >= 0.0
        total += float(width) * float(height)
    assert total == pytest.approx(side * side, rel=1e-9)
    fractions = logic_area_fractions()
    assert sum(fractions.values()) == pytest.approx(1.0)
    # ATLAS decomposition anchors.
    assert fractions["PE_Array"] == pytest.approx(13.13 / 45.43)
    assert fractions["SRAM_Global"] == pytest.approx(15.78 / 45.43)


def test_ptrace_power_layers_only() -> None:
    thermal = ThermalRCConfig()
    names = stack_block_names(thermal)
    # 4 DRAM dies + 3 logic blocks; passive HB layers carry no columns.
    assert names == [
        "DRAM_die3",
        "DRAM_die2",
        "DRAM_die1",
        "DRAM_die0",
        "PE_Array",
        "SRAM_Global",
        "NoC_MC_Ctrl",
    ]
    powers = {name: 1.0 for name in names}
    trace = render_ptrace(thermal, powers)
    header, row = trace.strip().splitlines()
    assert header.split("\t") == names
    assert len(row.split("\t")) == len(names)
    with pytest.raises(ValueError):
        render_ptrace(thermal, {"DRAM_die0": 1.0})


def test_ptrace_die_order_matches_lcf() -> None:
    """HotSpot reads trace columns in .lcf layer order (top die first)."""
    thermal = ThermalRCConfig()
    names = stack_block_names(thermal)
    lcf = render_lcf(thermal)
    positions = [lcf.index(f"DRAM die{die}") for die in (3, 2, 1, 0)]
    assert positions == sorted(positions)
    assert names[:4] == ["DRAM_die3", "DRAM_die2", "DRAM_die1", "DRAM_die0"]


def test_die_side_matches_footprint() -> None:
    side = die_side_m(480.0)
    assert side * side == pytest.approx(480e-6)
    assert side == pytest.approx(math.sqrt(480e-6))
