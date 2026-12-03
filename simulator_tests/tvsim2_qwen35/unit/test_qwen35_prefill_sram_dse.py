from __future__ import annotations

import pytest

from tvsim_core.targets.qwen35 import (
    FFN_SRAM_KIB,
    GDN_SRAM_KIB,
    GQA_SRAM_KIB,
    Qwen35PrefillConfig,
    audit_prefill,
    retained_x_macroblocks,
)


def test_p17_p20_capacity_contract() -> None:
    assert GDN_SRAM_KIB == 3776
    assert GQA_SRAM_KIB == 3330
    assert FFN_SRAM_KIB == {"stream_downacc": 1744, "full_h": 2240}
    assert audit_prefill(Qwen35PrefillConfig(sp_mib=4))["sram"]["required_logical_kib_per_core"] == 3776


def test_checkpoint_capacity_policy() -> None:
    assert [retained_x_macroblocks(sp) for sp in (4, 5, 6, 8)] == [1, 3, 5, 8]
    with pytest.raises(ValueError, match="below the GDN"):
        retained_x_macroblocks(3.5)


def test_cycles_and_weights_are_invariant_to_capacity() -> None:
    points = [audit_prefill(Qwen35PrefillConfig(sp_mib=sp)) for sp in (4, 5, 6)]
    assert points[0]["cycles"]["total"] == 440872960
    assert points[0]["ttft_ideal_s"] == pytest.approx(0.88174592)
    assert len({point["mac_count"] for point in points}) == 1
    assert len({point["dram_bytes"]["weight_read"] for point in points}) == 1


def test_extra_sram_reduces_checkpoint_traffic_but_not_ideal_time() -> None:
    sp4, sp5, sp6 = [audit_prefill(Qwen35PrefillConfig(sp_mib=sp)) for sp in (4, 5, 6)]
    assert sp5["dram_bytes"]["total"] < sp4["dram_bytes"]["total"]
    assert sp6["dram_bytes"]["total"] < sp5["dram_bytes"]["total"]
    assert sp4["ttft_ideal_s"] == sp5["ttft_ideal_s"] == sp6["ttft_ideal_s"]
    assert sp4["dram_bytes"]["activation_checkpoint_read"] == 7 * 8 * 31 * 512 * 1024
    assert sp5["dram_bytes"]["activation_checkpoint_read"] == 5 * 8 * 31 * 512 * 1024
    assert sp6["dram_bytes"]["activation_checkpoint_read"] == 3 * 8 * 31 * 512 * 1024


def test_current_coefficients_penalize_extra_capacity() -> None:
    sp4, sp5, sp6 = [audit_prefill(Qwen35PrefillConfig(sp_mib=sp)) for sp in (4, 5, 6)]
    assert sp4["energy_j"]["partial_total"] < sp5["energy_j"]["partial_total"]
    assert sp5["energy_j"]["partial_total"] < sp6["energy_j"]["partial_total"]
    assert sp5["energy_j"]["dram_estimated"] < sp4["energy_j"]["dram_estimated"]
    assert sp5["energy_j"]["p_sram_leakage_sensitivity"] > sp4["energy_j"]["p_sram_leakage_sensitivity"]


def test_ffn_full_h_also_fits_four_mib() -> None:
    for mode in ("stream_downacc", "full_h"):
        result = audit_prefill(Qwen35PrefillConfig(sp_mib=4, ffn_mode=mode))
        assert result["sram"]["logical_headroom_kib_per_core"] >= 320


def test_tier1_fill_drain_softmax_and_silu_contract() -> None:
    result = audit_prefill(Qwen35PrefillConfig(sp_mib=4))
    assert result["macro_cycles"]["assumptions"][
        "online_softmax_serialized_cycles_per_q_head_kv_tile"
    ] == 245
    assert result["macro_cycles"]["assumptions"][
        "ffn_silu_serialized_cycles_per_macroblock"
    ] == 6816
    assert result["macro_cycles"]["total"] == 479457202
    assert result["ttft_macro_s"] == pytest.approx(0.958914404)


def test_full_h_avoids_repeated_short_k_down_fill_drain() -> None:
    full_h = audit_prefill(Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h"))
    streamed = audit_prefill(Qwen35PrefillConfig(sp_mib=4, ffn_mode="stream_downacc"))
    # 32 layers × 8 macroblocks incur the Down scheduling difference.
    assert streamed["macro_cycles"]["total"] - full_h["macro_cycles"]["total"] == 197672960
    assert streamed["ttft_macro_s"] > full_h["ttft_macro_s"]


def test_tier1_energy_also_penalizes_unused_capacity_growth() -> None:
    sp4, sp5, sp6 = [audit_prefill(Qwen35PrefillConfig(sp_mib=sp)) for sp in (4, 5, 6)]
    assert sp4["energy_j"]["partial_total_macro"] < sp5["energy_j"]["partial_total_macro"]
    assert sp5["energy_j"]["partial_total_macro"] < sp6["energy_j"]["partial_total_macro"]
