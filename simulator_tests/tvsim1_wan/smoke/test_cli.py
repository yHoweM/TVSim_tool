"""Tests for the TVSim CLI."""

from __future__ import annotations

import json

import pytest

from tvsim_core.cli import build_parser, main


def test_tiny_cli_runs_and_outputs_json(tmp_path) -> None:
    output = tmp_path / "tiny.json"
    rc = main(["tiny", "tiny_dit", "--hardware", "modeled_asic_3d", "--output", str(output)])
    assert rc == 0
    data = json.loads(output.read_text())
    assert data["evidence_status"] == "tvsim_dispatch"
    assert data["makespan_ps"] > 0
    assert data["gemm_macs"] > 0


def test_wan_cli_runs_single_block(tmp_path) -> None:
    from pathlib import Path

    output = tmp_path / "wan.json"
    fixture = Path(__file__).parent.parent / "fixtures/wan_micro.json"
    rc = main([
        "wan",
        "--workload", str(fixture),
        "--hardware", "modeled_asic_3d",
        "--output", str(output),
    ])
    assert rc == 0
    data = json.loads(output.read_text())
    assert data["evidence_status"] == "tvsim_dispatch"
    assert data["makespan_ps"] > 0
    assert data["gemm_macs"] > 0


def test_wan_cli_lpddr5_backend_and_sram_switch(tmp_path) -> None:
    from pathlib import Path

    fixture = Path(__file__).parent.parent / "fixtures/wan_micro.json"
    output_sram = tmp_path / "wan_sram.json"
    rc = main([
        "wan",
        "--workload", str(fixture),
        "--hardware", "modeled_asic_3d",
        "--output", str(output_sram),
    ])
    assert rc == 0
    data_sram = json.loads(output_sram.read_text())
    assert data_sram["sram_memory_bytes"] > 0
    assert "GLOBAL_SRAM" in data_sram["memory_bytes_by_space"]

    output_direct = tmp_path / "wan_direct.json"
    rc = main([
        "wan",
        "--workload", str(fixture),
        "--hardware", "modeled_asic_3d",
        "--no-stage-through-sram",
        "--output", str(output_direct),
    ])
    assert rc == 0
    data_direct = json.loads(output_direct.read_text())
    assert data_direct["sram_memory_bytes"] == 0
    assert data_direct.get("memory_bytes_by_space", {}).get("GLOBAL_SRAM", {"read": 0, "write": 0}) == {"read": 0, "write": 0}


def test_wan_cli_per_space_backend_overrides(tmp_path) -> None:
    from pathlib import Path

    fixture = Path(__file__).parent.parent / "fixtures/wan_micro.json"
    output = tmp_path / "wan_per_space.json"
    rc = main([
        "wan",
        "--workload", str(fixture),
        "--hardware", "modeled_asic_3d",
        "--lpddr5-backend", "fixed",
        "--hb-wmem-backend", "fixed",
        "--output", str(output),
    ])
    assert rc == 0
    data = json.loads(output.read_text())
    assert data["evidence_status"] == "tvsim_dispatch"
    assert data["makespan_ps"] > 0
    assert data["gemm_macs"] > 0


def test_wan_cli_ramulator_lpddr5_fixture_runs(tmp_path) -> None:
    from pathlib import Path

    fixture = Path(__file__).parent.parent / "fixtures/wan_micro.json"
    output = tmp_path / "wan_ramulator.json"
    rc = main([
        "wan",
        "--workload", str(fixture),
        "--hardware", "modeled_asic_3d",
        "--lpddr5-backend", "ramulator",
        "--no-trace",
        "--output", str(output),
    ])
    assert rc == 0
    data = json.loads(output.read_text())
    assert data["evidence_status"] == "tvsim_dispatch"
    assert data["makespan_ps"] > 0
    assert data["gemm_macs"] > 0


def test_parser_rejects_missing_wan_workload() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["wan", "--hardware", "modeled_asic_3d"])


def test_tiny_cli_accepts_explicit_fixture_path(tmp_path) -> None:
    from pathlib import Path

    fixture = Path(__file__).parent.parent / "fixtures/tiny_dit.json"
    output = tmp_path / "tiny_fixture_run.json"
    rc = main(["tiny", str(fixture), "--output", str(output)])
    assert rc == 0
    data = json.loads(output.read_text())
    assert data["executed_blocks_by_state"] == {"W": 1, "H": 1, "M": 1}
