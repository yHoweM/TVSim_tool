"""Contracts for the manuscript 2D/3D Wan case-study runner."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from model_validation.runners.tvsim1_wan import run_2d_3d_case_study as case_study
from tvsim_core.dispatch.dispatcher import WanExecutionConfig
from tvsim_core.inputs import load_ai_workload_config
from tvsim_core.ir_generator.wan import build_wan_block
from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.memory.interface import MemorySpace, TrafficClass


@pytest.mark.parametrize(
    ("model", "architecture", "expected_name"),
    (
        ("1.3b", "3d", "wan21_1_3b_480p_warmup_step_3d_hbf.json"),
        ("1.3b", "2d", "wan21_1_3b_480p_warmup_step_2d_lpddr5.json"),
        ("14b", "3d", "wan21_14b_480p_warmup_step_3d_hbf.json"),
        ("14b", "2d", "wan21_14b_480p_warmup_step_2d_lpddr5.json"),
    ),
)
def test_default_output_name_is_semantic(
    model: str,
    architecture: str,
    expected_name: str,
) -> None:
    assert case_study._default_output(model, architecture, "warmup-step").name == expected_name


def test_cli_requires_one_model_and_one_architecture() -> None:
    with pytest.raises(SystemExit):
        case_study.main(["--model", "1.3b"])
    with pytest.raises(SystemExit):
        case_study.main(["--architecture", "3d"])


def test_warmup_case_records_complete_2d_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class ControlledDispatcher:
        def __init__(self, config, execution, *, trace_enabled, resource_graph, scheduler):
            captured.update(
                config=config,
                execution=execution,
                trace_enabled=trace_enabled,
                resource_graph=resource_graph,
                scheduler=scheduler,
            )

        def run(self):
            return SimpleNamespace(
                makespan_ps=123,
                busy_ps_by_resource={"pe_array": 10, "vector_pipeline": 5, "memory": 20},
                gemm_macs=100,
                vector_elements=50,
                vector_ops_by_opcode={"vquant": 25},
                memory_bytes_by_space={
                    "HB-WMEM": {"read": 0, "write": 0},
                    "LPDDR5": {"read": 80, "write": 20},
                    "GLOBAL_SRAM": {"read": 10, "write": 10},
                },
                local_sram_read_bytes=4,
                local_sram_write_bytes=4,
                rf_read_bytes=4,
                rf_write_bytes=4,
                weight_buffer_read_bytes=0,
                weight_buffer_write_bytes=0,
                executed_blocks_by_state={"W": 1, "H": 0, "M": 0},
                naive_stale_hit_executions=0,
                naive_stale_tensor_loads=0,
            )

    monkeypatch.setattr(case_study, "WanDispatcher", ControlledDispatcher)
    payload = case_study.run_case("1.3b", "2d")
    contract = payload["run_contract"]

    assert payload["simulation_scope"] == "one_full_compute_warmup_step"
    assert payload["vector_ops_by_opcode"]["vquant"] > 0
    assert contract["workload_profile"] == "wan21_1_3b_480p"
    assert contract["hardware_profile"] == "modeled_asic_2d"
    assert len(contract["workload_digest_sha256"]) == 64
    assert len(contract["hardware_digest_sha256"]) == 64
    assert contract["visual_tokens"] == 32760
    assert contract["simulated_steps"] == 1
    assert contract["schedule_pattern"] == "W"
    assert contract["attention_backend"] == "sageattn2pp"
    assert contract["attention_mode"] == "fused_tiled"
    assert contract["gemm_compute_dtype"] == "int8"
    assert contract["weight_storage_dtype"] == "bf16"
    assert contract["norm_residual_dtype"] == "bf16"
    assert contract["lpddr5_capacity_bytes"] == 32_000_000_000
    assert contract["capacity_unit"] == "decimal_GB"
    assert contract["shared_lpddr5_2d"] is True
    assert contract["lpddr5_resident_bytes"] == 2_600_000_000
    assert contract["cluster_weight_buffer_total_bytes"] == 0
    assert contract["cluster_weight_buffer_bytes_each"] == 0
    assert contract["cluster_weight_buffer_count"] == 0
    assert contract["compute_cores"] == 8
    assert contract["system_dma_channels"] == 8
    assert contract["scheduler"] == "round_robin_tile_to_core"
    assert contract["simulation_aggregation_bytes"] == 64
    assert contract["memory_timing_mode"] == "tile_events"
    assert contract["tile_buffer_slots"] == 2
    assert contract["memory_timing_scope"]["tile_global_local_rf_timing_events"] is True
    assert contract["memory_timing_scope"]["offchip_tensor_fetch"] == "task_region_streaming"
    assert contract["memory_timing_scope"]["offchip_output_writeback"] == "task_region_streaming"
    assert contract["memory_timing_scope"]["physical_transaction_bytes"] == 64
    assert contract["memory_timing_scope"]["global_sram_residency"] == "bounded_refcount_lru"
    assert contract["noc_credits"] == 12
    assert contract["noc_latency_ps"] == 3000
    assert captured["trace_enabled"] is False


def test_14b_profile_uses_production_tokens_and_mixed_precision() -> None:
    workload = load_ai_workload_config("wan21_14b_480p")
    execution = WanExecutionConfig.from_workload_and_hardware(
        workload,
        hardware="modeled_asic_3d",
    )
    assert workload.visual_tokens == 32760
    assert execution.attention_mode == "fused_tiled"
    assert execution.gemm_compute_dtype == "int8"
    assert execution.static_weight_element_bytes == 2
    assert execution.lpddr5_capacity_bytes == 32_000_000_000
    assert execution.shared_lpddr5_2d is False


def test_2d_lowering_quantizes_gemm_inputs_and_routes_weights_to_lpddr5() -> None:
    workload = load_ai_workload_config("wan21_1_3b_480p")
    execution = WanExecutionConfig.from_workload_and_hardware(
        workload,
        hardware="modeled_asic_2d",
    )
    lowered = lower_dit_block(
        build_wan_block(workload.to_wan_config()),
        LoweringConfig(
            tile_m=execution.tile_m,
            tile_n=execution.tile_n,
            tile_k=execution.tile_k,
            vector_chunk=execution.vector_chunk,
            element_bytes=2,
            gemm_element_bytes=execution.gemm_element_bytes,
            static_weight_element_bytes=execution.static_weight_element_bytes,
            attention_element_bytes=execution.attention_element_bytes,
            aggregate_folds=True,
            coarse_gemm=True,
            coarse_vector=True,
            attention_mode=execution.attention_mode,
            shared_lpddr5_2d=execution.shared_lpddr5_2d,
            sram_capacity_bytes=execution.sram_capacity_bytes,
            q_block_size=execution.tile_m,
            kv_block_size=execution.attention_kv_tile,
        ),
    )

    quantized_elements = sum(
        operator.vector_opcode_counts.get("vquant", 0)
        for operator in lowered.operators
    )
    weight_spaces = {
        transfer.memory_space
        for operator in lowered.operators
        for transfer in operator.memory_transfers
        if transfer.traffic_class is TrafficClass.STATIC_WEIGHT
    }
    assert quantized_elements > 0
    assert weight_spaces == {MemorySpace.LPDDR5}
