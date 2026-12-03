from pathlib import Path

import pytest

from tvsim_core.area.asap7 import (
    ASAP7Config,
    DEFAULT_YOSYS,
    merge_liberty_texts,
    parse_stat_report,
    render_yosys_script,
    run_asap7_synthesis,
)


def test_merge_liberty_texts_keeps_all_cell_groups():
    first = "library (a) { voltage_map (VDD, 0.7); cell (AND2) { area: 1.0; } }\n"
    second = "library (b) { cell (XOR2) { area: 2.0; } }\n"
    merged = merge_liberty_texts([first, second])
    assert merged.count("cell (AND2)") == 1
    assert merged.count("cell (XOR2)") == 1
    assert merged.count("voltage_map") == 1
    assert merged.rstrip().endswith("}")


def test_parse_yosys_stat_report():
    cells, area = parse_stat_report(
        "   Number of cells:                 42\n"
        "   Chip area for module '\\mac8': 123.456000\n"
    )
    assert cells == 42
    assert area == pytest.approx(123.456)

    cells, area = parse_stat_report(
        "       77    7.377 cells\n"
        "   Chip area for module '\\add16': 7.377480\n"
    )
    assert cells == 77
    assert area == pytest.approx(7.37748)


def test_yosys_script_supports_timing_mapping_and_hierarchy(tmp_path: Path):
    script = render_yosys_script(
        [Path("lane.sv")], "lane", tmp_path / "asap7.lib", tmp_path,
        abc_script=Path("abc_speed.script"), abc_delay_ps=2000.0, flatten=False,
    )
    assert "synth -top lane -noabc" in script
    assert "-script" in script and "abc_speed.script" in script
    assert "-D 2000" in script


def _asap7_available(config: ASAP7Config) -> bool:
    return all(path.is_file() for path in (config.device_model, *config.liberty_files()))


def test_asap7_inputs_are_complete():
    config = ASAP7Config()
    if not _asap7_available(config):
        pytest.skip("ASAP7 checkout is not available")
    config.validate()
    assert config.voltage_v == pytest.approx(0.70)


def test_asap7_add16_synthesis_smoke(tmp_path: Path):
    config = ASAP7Config()
    if not DEFAULT_YOSYS.is_file() or not _asap7_available(config):
        pytest.skip("project-local ASAP7/Yosys toolchain is not available")
    rtl = Path("model_validation/runners/asap7_calibration/rtl/add16.v").resolve()
    result = run_asap7_synthesis([rtl], "add16", tmp_path, config=config)
    assert result["cell_count"] > 0
    assert result["area_um2"] > 0
    assert result["area_mm2"] == pytest.approx(result["area_um2"] * 1e-6)
    assert (tmp_path / "netlist.v").is_file()
