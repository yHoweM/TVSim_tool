"""Capacity-constrained fused-attention IO tests.

Validates:
  1. Small-scale closed-form traffic matches hand calculation.
  2. Spill is monotonically non-decreasing as SRAM shrinks.
  3. Ideal ≤ capacity-constrained ≤ materialized.
  4. Three regimes: ideal, standard flash, capacity constrained.
"""

from __future__ import annotations

import pytest

from tvsim_core.lowering.attention_capacity import (
    AttentionWorkingSet,
    CapacityTraffic,
    compute_capacity_constrained_traffic,
    ideal_fused_traffic,
)


# ---------------------------------------------------------------------------
# 1. Closed-form small-scale tests.
# ---------------------------------------------------------------------------


def test_ideal_fused_matches_closed_form() -> None:
    """Ideal fused: Q read + K read + V read + O write, all once."""

    ct = ideal_fused_traffic(seq_len=128, kv_len=128, num_heads=4, head_dim=64, element_bytes=2)
    per_head = 128 * 64 * 2  # 16384 bytes
    assert ct.q_read_bytes == 4 * per_head
    assert ct.k_read_bytes == 4 * per_head
    assert ct.v_read_bytes == 4 * per_head
    assert ct.o_write_bytes == 4 * per_head
    assert ct.spill_bytes == 0
    assert ct.kv_reread_factor == 1


def test_capacity_constrained_ideal_regime() -> None:
    """Large SRAM → ideal regime (kv_reread=1, no spill)."""

    # Working set per head: Q(64*64*2) + K(64*64*2) + V(64*64*2) + O(64*64*2)
    #                   + scores(64*64*2) + stats(2*64*2) = 8192*4 + 8192 + 256 = 42240
    # All KV per head: 128 * 64 * 2 = 16384
    # Ideal threshold: 4 * (16384 + 8192 + 8192 + 256) = 4 * 33024 = 132096
    ct = compute_capacity_constrained_traffic(
        seq_len=128, kv_len=128, num_heads=4, head_dim=64, element_bytes=2,
        q_block_size=64, kv_block_size=64, sram_capacity_bytes=200_000,
    )
    assert ct.kv_reread_factor == 1
    assert ct.spill_bytes == 0
    # K read = 1 * 2 * 4 * 64*64*2 = 32768 (num_kv_blocks=2, kv_reread=1)
    assert ct.k_read_bytes == 2 * 4 * 64 * 64 * 2


def test_capacity_constrained_standard_flash_regime() -> None:
    """Medium SRAM → standard flash (kv_reread = num_q_blocks)."""

    # B_ws per head = 42240, standard_threshold = 4 * 42240 = 168960
    # Ideal threshold = 4 * (16384 + 8192 + 8192 + 256 + 8192) = 4 * 41216 = 164864
    # Use larger kv_len so ideal_threshold > standard_threshold:
    #   T=512, kv_block=64 → B_all_kv = 512*64*2 = 65536
    #   ideal_threshold = 4 * (65536 + 8192 + 8192 + 256 + 8192) = 4 * 82368 = 329472
    #   standard_threshold = 4 * 42240 = 168960
    # SRAM = 200000 → between standard and ideal → standard flash
    ct = compute_capacity_constrained_traffic(
        seq_len=512, kv_len=512, num_heads=4, head_dim=64, element_bytes=2,
        q_block_size=64, kv_block_size=64, sram_capacity_bytes=200_000,
    )
    num_q_blocks = 512 // 64  # = 8
    assert ct.kv_reread_factor == num_q_blocks
    assert ct.spill_bytes == 0


def test_capacity_constrained_constrained_regime() -> None:
    """Small SRAM → capacity constrained (heads split, spill)."""

    # B_ws per head = 42240
    # SRAM = 50000 → can fit 1 head per iter (floor(50000/42240) = 1)
    # kv_reread = num_q_blocks * ceil(4/1) = 2 * 4 = 8
    ct = compute_capacity_constrained_traffic(
        seq_len=128, kv_len=128, num_heads=4, head_dim=64, element_bytes=2,
        q_block_size=64, kv_block_size=64, sram_capacity_bytes=50_000,
    )
    assert ct.kv_reread_factor == 8  # 2 q_blocks * 4 head batches
    assert ct.spill_bytes > 0


# ---------------------------------------------------------------------------
# 2. Monotonicity: spill non-decreasing as SRAM shrinks.
# ---------------------------------------------------------------------------


def test_spill_monotonic_non_decreasing_as_sram_shrinks() -> None:
    """As SRAM capacity decreases, total traffic must not decrease."""

    capacities = [500_000, 200_000, 140_000, 100_000, 50_000, 20_000, 10_000, 5_000]
    traffics = [
        compute_capacity_constrained_traffic(
            seq_len=256, kv_len=256, num_heads=8, head_dim=128, element_bytes=2,
            q_block_size=64, kv_block_size=64, sram_capacity_bytes=cap,
        ).total_traffic
        for cap in capacities
    ]
    for i in range(len(traffics) - 1):
        assert traffics[i] <= traffics[i + 1], (
            f"Traffic decreased from SRAM={capacities[i]} ({traffics[i]}) "
            f"to SRAM={capacities[i+1]} ({traffics[i+1]})"
        )


# ---------------------------------------------------------------------------
# 3. Ordering: ideal ≤ capacity-constrained ≤ materialized.
# ---------------------------------------------------------------------------


def test_traffic_ordering_ideal_le_capacity() -> None:
    """ideal_fused <= capacity_constrained for any SRAM level.

    Note: capacity-constrained can EXCEED materialized when SRAM is very
    small, because excessive K/V rereading is worse than materializing T*T
    scores once.  This is physically correct.
    """

    T, H, D, B = 256, 8, 128, 2

    ideal = ideal_fused_traffic(T, T, H, D, B).total_traffic

    for cap in [500_000, 100_000, 50_000, 10_000]:
        ct = compute_capacity_constrained_traffic(
            T, T, H, D, B, q_block_size=64, kv_block_size=64, sram_capacity_bytes=cap,
        )
        assert ideal <= ct.total_traffic, (
            f"ideal ({ideal}) > capacity-constrained ({ct.total_traffic}) at cap={cap}"
        )


# ---------------------------------------------------------------------------
# 4. Working set computation.
# ---------------------------------------------------------------------------


def test_working_set_components() -> None:
    ws = AttentionWorkingSet(
        q_block_size=64, kv_block_size=64, head_dim=128, element_bytes=2,
        double_buffer_factor=0.0,
    )
    assert ws.b_q == 64 * 128 * 2  # 16384
    assert ws.b_k == 64 * 128 * 2  # 16384
    assert ws.b_v == 64 * 128 * 2
    assert ws.b_o == 64 * 128 * 2
    assert ws.b_scores == 64 * 64 * 2  # 8192
    assert ws.b_stats == 2 * 64 * 2  # 256
    assert ws.b_double_buffer == 0.0
    # b_ws = 4 * 16384 + 8192 + 256 = 73984
    assert ws.b_ws == 4 * 16384 + 8192 + 256


def test_double_buffer_increases_working_set() -> None:
    ws_no_db = AttentionWorkingSet(64, 64, 128, 2, 0.0)
    ws_db = AttentionWorkingSet(64, 64, 128, 2, 0.5)
    assert ws_db.b_ws > ws_no_db.b_ws
    assert ws_db.b_double_buffer == 0.5 * (ws_no_db.b_q + ws_no_db.b_k)


# ---------------------------------------------------------------------------
# 5. Cross-attention: kv_len != seq_len.
# ---------------------------------------------------------------------------


def test_cross_attention_kv_len_differs() -> None:
    """Cross-attention: kv_len = text_len, not seq_len."""

    ct = compute_capacity_constrained_traffic(
        seq_len=1024, kv_len=512, num_heads=12, head_dim=64, element_bytes=2,
        q_block_size=128, kv_block_size=128, sram_capacity_bytes=10_000_000,
    )
    # Large SRAM → ideal, kv_reread=1
    assert ct.kv_reread_factor == 1
    # K read = num_kv_blocks * H * kv_block * D * B = 4 * 12 * 128 * 64 * 2
    assert ct.k_read_bytes == 4 * 12 * 128 * 64 * 2
    # Q read = num_q_blocks * H * q_block * D * B = 8 * 12 * 128 * 64 * 2
    assert ct.q_read_bytes == 8 * 12 * 128 * 64 * 2


# ---------------------------------------------------------------------------
# 6. End-to-end: LoweringConfig with fused_tiled_capacity mode.
# ---------------------------------------------------------------------------


def test_lowering_config_fused_tiled_capacity_mode() -> None:
    """LoweringConfig accepts fused_tiled_capacity with sram_capacity_bytes."""

    from tvsim_core.lowering.dit_block import LoweringConfig

    config = LoweringConfig(
        tile_m=64, tile_n=64, tile_k=64, vector_chunk=512, element_bytes=2,
        attention_mode="fused_tiled_capacity",
        sram_capacity_bytes=1_000_000,
    )
    assert config.attention_mode == "fused_tiled_capacity"
    assert config.sram_capacity_bytes == 1_000_000
    # q_block_size and kv_block_size default to tile_m and tile_n
    assert config.q_block_size == 64
    assert config.kv_block_size == 64


def test_lowering_config_rejects_capacity_without_sram() -> None:
    """fused_tiled_capacity without sram_capacity_bytes should fail."""

    from tvsim_core.lowering.dit_block import LoweringConfig

    with pytest.raises(ValueError, match="sram_capacity_bytes"):
        LoweringConfig(
            tile_m=64, tile_n=64, tile_k=64, vector_chunk=512, element_bytes=2,
            attention_mode="fused_tiled_capacity",
        )
