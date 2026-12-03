"""Jetson/RTX air-cooling boundary generation checks."""
import math

from third_party.hotspot.dse81_floorplan import render_hotspot_config_dse
from tvsim_core.energy.thermal import ThermalRCConfig


def test_jetson_and_rtx5090_air_profiles():
    thermal = ThermalRCConfig()
    side = math.sqrt(300e-6)
    jetson = render_hotspot_config_dse(thermal, side, "jetson_air")
    assert "-r_convec\t\t\t0.58000000" in jetson
    assert "-ambient\t\t\t323.15" in jetson
    rtx = render_hotspot_config_dse(thermal, side, "rtx5090_air")
    assert "-r_convec\t\t\t0.11304348" in rtx
    assert "-ambient\t\t\t298.15" in rtx
