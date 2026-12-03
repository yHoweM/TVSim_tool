"""Capacity-constrained fused attention working-set and traffic model.

Computes the SRAM working set for tiled flash attention and determines
K/V reread counts and spill/reload traffic when the working set exceeds
the available SRAM capacity.

Three regimes:

1. **Ideal fused** (``sram_capacity >= H * (B_all_KV + B_Q + B_O + B_stats)``):
   All KV blocks fit alongside one Q-block's working set.
   K/V read once.  This is the lower bound (current ``fused_tiled`` mode).

2. **Standard flash** (``sram_capacity >= H * B_ws``):
   One Q×KV iteration fits for all heads, but not all KV blocks simultaneously.
   K/V reread ``num_q_blocks`` times.

3. **Capacity constrained** (``sram_capacity < H * B_ws``):
   Cannot fit all heads simultaneously.  K/V reread
   ``num_q_blocks * ceil(H / heads_per_iter)`` times, plus O-accumulator
   spill/reload traffic.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor


@dataclass(frozen=True)
class AttentionWorkingSet:
    """Per-head byte costs for one Q-block × KV-block iteration."""

    q_block_size: int
    kv_block_size: int
    head_dim: int
    element_bytes: int
    double_buffer_factor: float

    @property
    def b_q(self) -> int:
        return self.q_block_size * self.head_dim * self.element_bytes

    @property
    def b_k(self) -> int:
        return self.kv_block_size * self.head_dim * self.element_bytes

    @property
    def b_v(self) -> int:
        return self.kv_block_size * self.head_dim * self.element_bytes

    @property
    def b_o(self) -> int:
        return self.q_block_size * self.head_dim * self.element_bytes

    @property
    def b_scores(self) -> int:
        return self.q_block_size * self.kv_block_size * self.element_bytes

    @property
    def b_stats(self) -> int:
        return 2 * self.q_block_size * self.element_bytes

    @property
    def b_double_buffer(self) -> float:
        return self.double_buffer_factor * (self.b_q + self.b_k)

    @property
    def b_ws(self) -> int:
        """Working set for one Q×KV iteration, per head."""

        return int(
            self.b_q + self.b_k + self.b_v + self.b_o + self.b_scores + self.b_stats + self.b_double_buffer
        )

    def b_all_kv(self, kv_len: int) -> int:
        """Total KV size for all KV blocks, per head."""

        return kv_len * self.head_dim * self.element_bytes


@dataclass(frozen=True)
class CapacityTraffic:
    """Capacity-constrained attention traffic for one attention layer."""

    q_read_bytes: int
    k_read_bytes: int
    v_read_bytes: int
    o_write_bytes: int
    spill_bytes: int
    kv_reread_factor: int

    @property
    def total_read(self) -> int:
        return self.q_read_bytes + self.k_read_bytes + self.v_read_bytes

    @property
    def total_write(self) -> int:
        return self.o_write_bytes + self.spill_bytes

    @property
    def total_traffic(self) -> int:
        return self.total_read + self.total_write


def compute_capacity_constrained_traffic(
    seq_len: int,
    kv_len: int,
    num_heads: int,
    head_dim: int,
    element_bytes: int,
    q_block_size: int,
    kv_block_size: int,
    sram_capacity_bytes: int,
    double_buffer_factor: float = 0.0,
) -> CapacityTraffic:
    """Compute capacity-constrained fused attention traffic.

    Parameters
    ----------
    seq_len
        Number of query tokens (T).
    kv_len
        Number of key/value tokens (T for self-attn, L for cross-attn).
    num_heads
        Number of attention heads (H).
    head_dim
        Per-head dimension (D).
    element_bytes
        Bytes per element (dtype width).
    q_block_size
        Q tile size in tokens.
    kv_block_size
        KV tile size in tokens.
    sram_capacity_bytes
        Total SRAM capacity available for attention working set.
    double_buffer_factor
        Fraction of (B_Q + B_K) to add for double buffering (0.0 = none).
    """

    if min(seq_len, kv_len, num_heads, head_dim, element_bytes, q_block_size, kv_block_size) <= 0:
        raise ValueError("all attention parameters must be positive")
    if sram_capacity_bytes <= 0:
        raise ValueError("sram_capacity_bytes must be positive")

    ws = AttentionWorkingSet(
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
        head_dim=head_dim,
        element_bytes=element_bytes,
        double_buffer_factor=double_buffer_factor,
    )

    num_q_blocks = ceil(seq_len / q_block_size)
    num_kv_blocks = ceil(kv_len / kv_block_size)

    b_all_kv = ws.b_all_kv(kv_len)
    b_ws = ws.b_ws

    # Determine KV reread factor and spill.
    # Ideal: SRAM can hold all KV blocks + Q/O/stats/scores for one iteration.
    ideal_threshold = num_heads * (b_all_kv + ws.b_q + ws.b_o + ws.b_stats + ws.b_scores)
    standard_threshold = num_heads * b_ws

    if sram_capacity_bytes >= ideal_threshold:
        # Ideal: all KV fit in SRAM, read once.
        kv_reread = 1
        spill = 0
    elif sram_capacity_bytes >= standard_threshold:
        # Standard flash: one iteration fits for all heads, KV reread per Q-block.
        kv_reread = num_q_blocks
        spill = 0
    else:
        # Capacity constrained: can't fit all heads simultaneously.
        heads_per_iter = max(1, floor(sram_capacity_bytes / b_ws))
        kv_reread = num_q_blocks * ceil(num_heads / heads_per_iter)
        # O-accumulator spill/reload: when heads don't fit, O must be
        # spilled to LPDDR5 and reloaded per head batch.
        head_batches = ceil(num_heads / heads_per_iter)
        spill = num_q_blocks * head_batches * num_heads * ws.b_o

    q_read = num_q_blocks * num_heads * ws.b_q
    k_read = kv_reread * num_kv_blocks * num_heads * ws.b_k
    v_read = kv_reread * num_kv_blocks * num_heads * ws.b_v
    o_write = num_q_blocks * num_heads * ws.b_o

    return CapacityTraffic(
        q_read_bytes=q_read,
        k_read_bytes=k_read,
        v_read_bytes=v_read,
        o_write_bytes=o_write,
        spill_bytes=spill,
        kv_reread_factor=kv_reread,
    )


def ideal_fused_traffic(
    seq_len: int,
    kv_len: int,
    num_heads: int,
    head_dim: int,
    element_bytes: int,
) -> CapacityTraffic:
    """Ideal fused traffic: K/V read once, no spill."""

    q_read = seq_len * num_heads * head_dim * element_bytes
    k_read = kv_len * num_heads * head_dim * element_bytes
    v_read = kv_len * num_heads * head_dim * element_bytes
    o_write = seq_len * num_heads * head_dim * element_bytes
    return CapacityTraffic(
        q_read_bytes=q_read,
        k_read_bytes=k_read,
        v_read_bytes=v_read,
        o_write_bytes=o_write,
        spill_bytes=0,
        kv_reread_factor=1,
    )
