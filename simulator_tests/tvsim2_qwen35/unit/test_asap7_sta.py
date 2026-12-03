from pathlib import Path

import pytest

from tvsim_core.area.asap7_sta import render_sta_script


def test_sta_script_registered_clock_and_reports(tmp_path: Path):
    script = render_sta_script(
        "bf16_div_1cycle", tmp_path / "asap7.lib", tmp_path / "netlist.v",
        tmp_path, registered=True, clock_period_ns=2.0,
    )
    assert "create_clock -name clk -period 2000.000000 [get_ports clk]" in script
    assert "get_ports {a b}" in script
    assert "report_wns" in script
    assert "report_tns" in script


def test_sta_script_combinational_virtual_clock(tmp_path: Path):
    script = render_sta_script(
        "bf16_add_comb", tmp_path / "asap7.lib", tmp_path / "netlist.v",
        tmp_path, registered=False,
    )
    assert "create_clock -name vclk" in script
    assert "set_input_delay 0.0 -clock vclk [all_inputs]" in script
    with pytest.raises(ValueError):
        render_sta_script(
            "bf16_add_comb", tmp_path / "asap7.lib", tmp_path / "netlist.v",
            tmp_path, registered=False, clock_period_ns=0,
        )
