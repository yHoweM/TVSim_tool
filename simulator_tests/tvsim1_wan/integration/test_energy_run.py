from __future__ import annotations

from tvsim_core.energy.modeled.run_energy import (
    _ert_from_hardware,
    _load_workload,
    build_action_counts,
    evaluate_energy,
)
from tvsim_core.inputs import load_hardware_config


def test_load_workload_by_basename() -> None:
    wl = _load_workload("tiny_dit")
    assert wl.profile_name == "tiny-dit"


def test_load_workload_by_path() -> None:
    wl = _load_workload("simulator_tests/tvsim1_wan/fixtures/wan_micro.json")
    assert wl.profile_name == "wan-micro-fixture"


def test_ert_from_hardware_prefers_json_tables() -> None:
    hw = load_hardware_config("modeled_asic_3d")
    ert = _ert_from_hardware(hw)
    # MAC should come from hardware JSON, not public ERT.
    assert ert["mac_int8"].typical == hw.energy.mac_pj_per_op["int8"]
    # Memory read/write should come from hardware JSON.
    assert ert["lpddr5_read_byte"].typical == hw.energy.memory_pj_per_byte["lpddr5_read"]
    assert ert["hb_wmem_read_byte"].typical == hw.energy.memory_pj_per_byte["hb_wmem_read"]


def test_build_action_counts_include_all_spaces() -> None:
    class FakeResult:
        gemm_macs = 1_000_000
        vector_elements = 100_000
        memory_bytes_by_space = {
            "GLOBAL_SRAM": {"read": 1000, "write": 2000},
            "HB-WMEM": {"read": 3000, "write": 0},
            "LPDDR5": {"read": 4000, "write": 5000},
        }
        local_sram_read_bytes = 6000
        local_sram_write_bytes = 7000
        rf_read_bytes = 8000
        rf_write_bytes = 9000

    counts = build_action_counts(FakeResult(), weight_dt="bf16")  # type: ignore[arg-type]
    assert counts.counts["mac_bf16"] == 1_000_000
    assert counts.counts["lpddr5_read_byte"] == 4000
    assert counts.counts["lpddr5_write_byte"] == 5000
    assert counts.counts["hb_wmem_read_byte"] == 3000
    assert counts.counts["global_sram_read_byte"] == 1000
    assert counts.counts["local_sram_read_byte"] == 6000
    assert counts.counts["local_sram_write_byte"] == 7000
    assert counts.counts["vector_rf_read_byte"] == 8000
    assert counts.counts["vector_rf_write_byte"] == 9000


def test_evaluate_energy_wan_micro_fixed_backend() -> None:
    result = evaluate_energy(
        "simulator_tests/tvsim1_wan/fixtures/wan_micro.json",
        "modeled_asic_3d",
        lpddr5_backend="fixed",
        hb_wmem_backend="fixed",
    )
    assert result["makespan_ps"] > 0
    assert result["gemm_macs"] > 0
    assert result["energy_total_j"] > 0
    assert result["avg_power_w"] > 0
    # Memory breakdown must be present for all spaces.
    by_component = result["energy_by_component_pj"]
    assert "lpddr5" in by_component
    assert "hb_wmem" in by_component
    assert "global_sram" in by_component
    assert "pe_array" in by_component


def test_evaluate_energy_tiny_dit_fixed_backend() -> None:
    result = evaluate_energy(
        "tiny_dit",
        "modeled_asic_3d",
        lpddr5_backend="fixed",
        hb_wmem_backend="fixed",
    )
    assert result["makespan_ps"] > 0
    assert result["energy_total_j"] > 0
    assert result["avg_power_w"] > 0
