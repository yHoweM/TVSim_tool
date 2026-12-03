from __future__ import annotations

import pytest

from tvsim_core.energy.thermal import (
    REFRESH_MS_COOL,
    REFRESH_MS_HOT,
    TIER_SCALE_MAX,
    ThermalRCConfig,
    check_dram_energy_conservation,
    steady_state_temperatures,
    tier_scale_from_temperature,
)


def _hand_calc_config() -> ThermalRCConfig:
    """Small 3-node chain (logic + 2 DRAM dies) with round resistances."""
    return ThermalRCConfig(
        stack_area_mm2=100.0,  # A = 1e-4 m^2
        coolant_temp_c=45.0,
        htc_w_per_m2k=1000.0,  # R_coldplate = 10 K/W
        tim_k_w_per_mk=2.0,
        tim_thickness_um=100.0,  # R_tim = 0.5 K/W
        logic_si_thickness_um=500.0,
        logic_si_k_w_per_mk=100.0,  # R_logic_si = 0.05 K/W
        dram_die_thickness_um=50.0,
        dram_si_k_w_per_mk=100.0,  # R_dram_si = 0.005 K/W
        hb_interface_r_k_per_w=1.0,
        num_dram_dies=2,
    )


def test_rc_chain_hand_calculation() -> None:
    config = _hand_calc_config()
    # Segments: R0 = 10 + 0.5 + 0.05 = 10.55; R1 = R2 = 1 + 0.005 = 1.005.
    assert config.segment_resistances() == pytest.approx([10.55, 1.005, 1.005])
    # P_logic = 1 W, P_die0 = 0.5 W, P_die1 = 0.25 W.
    state = steady_state_temperatures(config, 1.0, [0.5, 0.25])
    # T_logic = 45 + 10.55 * (1 + 0.5 + 0.25)
    assert state.logic_c == pytest.approx(63.4625, abs=1e-6)
    # T_die0 = T_logic + 1.005 * (0.5 + 0.25)
    assert state.dram_die_c[0] == pytest.approx(64.21625, abs=1e-6)
    # T_die1 = T_die0 + 1.005 * 0.25
    assert state.dram_die_c[1] == pytest.approx(64.4675, abs=1e-6)
    assert state.coolant_c == 45.0


def test_zero_power_equals_coolant_everywhere() -> None:
    config = ThermalRCConfig()
    state = steady_state_temperatures(config, 0.0, [0.0, 0.0, 0.0, 0.0])
    assert state.logic_c == config.coolant_temp_c
    assert all(t == config.coolant_temp_c for t in state.dram_die_c)
    assert len(state.dram_die_c) == 4


def test_power_must_match_die_count() -> None:
    config = ThermalRCConfig()
    with pytest.raises(ValueError):
        steady_state_temperatures(config, 1.0, [0.1, 0.1])
    with pytest.raises(ValueError):
        steady_state_temperatures(config, -1.0, [0.0] * 4)


def test_tier_scale_boundaries() -> None:
    cool = tier_scale_from_temperature(84.9)
    assert (cool.tier_scale, cool.refresh_ms, cool.over_limit) == (
        1.0,
        REFRESH_MS_COOL,
        False,
    )
    edge = tier_scale_from_temperature(85.0)
    assert (edge.tier_scale, edge.refresh_ms, edge.over_limit) == (
        1.0,
        REFRESH_MS_COOL,
        False,
    )
    mid = tier_scale_from_temperature(100.0)
    assert mid.tier_scale == pytest.approx(1.3, abs=1e-12)  # 1 + 0.6 * 15/30
    assert mid.refresh_ms == REFRESH_MS_HOT
    assert not mid.over_limit
    hot = tier_scale_from_temperature(115.0)
    assert hot.tier_scale == pytest.approx(TIER_SCALE_MAX, abs=1e-12)
    assert hot.refresh_ms == REFRESH_MS_HOT
    assert not hot.over_limit
    beyond = tier_scale_from_temperature(200.0)
    assert beyond.tier_scale == TIER_SCALE_MAX
    assert beyond.refresh_ms == REFRESH_MS_HOT
    assert beyond.over_limit


def test_tier_scale_monotonic_in_between() -> None:
    scales = [
        tier_scale_from_temperature(t).tier_scale for t in (85.0, 90.0, 100.0, 110.0, 115.0)
    ]
    assert scales == sorted(scales)
    assert scales[0] == 1.0
    assert scales[-1] == pytest.approx(TIER_SCALE_MAX)


def test_energy_conservation_pass_and_fail() -> None:
    # Padding within 0.1% passes.
    ok = check_dram_energy_conservation(1_000_500, 1_000_000)
    assert ok.passed
    assert ok.rel_error == pytest.approx(0.0005)
    # A 1% mismatch must be flagged.
    bad = check_dram_energy_conservation(1_010_000, 1_000_000)
    assert not bad.passed
    assert bad.rel_error == pytest.approx(0.01)
    # Exact boundary passes (<=).
    edge = check_dram_energy_conservation(1_001_000, 1_000_000)
    assert edge.passed
    with pytest.raises(ValueError):
        check_dram_energy_conservation(0, 0)


def test_default_config_resistances_sane() -> None:
    """Order-of-magnitude guard on the default 4-die chain."""
    config = ThermalRCConfig()
    segments = config.segment_resistances()
    assert len(segments) == 5
    # Cold-plate convection dominates: 1/(1e4 * 480e-6) ~= 0.208 K/W.
    assert segments[0] == pytest.approx(0.22965, rel=1e-3)
    # Inter-die segments are mK/W scale (thin dies, large footprint).
    for seg in segments[1:]:
        assert seg == pytest.approx(1.7038e-3, rel=1e-3)
