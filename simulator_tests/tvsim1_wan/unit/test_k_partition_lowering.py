"""Architecture-aligned K-partition GEMM lowering tests."""
from tvsim_core.lowering.gemm import GemmOp, lower_gemm_k_partition


def test_k_partition_preserves_macs_and_slice_shapes():
    op = GemmOp("gemm", 64, 4096, 4096, 64, 64, 64)
    tiles = lower_gemm_k_partition(op, 16)
    assert len(tiles) == 64 * 16
    assert sum(t.m_size * t.n_size * t.k_size for t in tiles) == 64 * 4096 * 4096
    first = [t for t in tiles if t.m_start == 0 and t.n_start == 0]
    assert len(first) == 16
    assert [t.k_start for t in first] == list(range(0, 4096, 256))
    assert all(t.k_size == 256 for t in first)
    assert all(t.compressed_fold_count == 4 for t in first)
    assert all(t.depends_on == () for t in first)
    assert len({t.tile_id for t in tiles}) == len(tiles)


def test_k_partition_ffn_slice_matches_structural_skew():
    op = GemmOp("down", 64, 4096, 12288, 64, 64, 64)
    tiles = lower_gemm_k_partition(op, 16)
    first = next(t for t in tiles if t.m_start == 0 and t.n_start == 0 and t.fold_index == 0)
    assert first.k_size == 768
    assert first.compressed_fold_count == 12
    # 12 represented K folds: 12*126 skew + 768 body cycles.
    assert first.total_cycles == 12 * 126 + 768


def test_k_partition_uneven_and_small_k():
    op = GemmOp("small", 16, 128, 65, 64, 64, 64)
    tiles = lower_gemm_k_partition(op, 4)
    assert sum(t.m_size * t.n_size * t.k_size for t in tiles) == 16 * 128 * 65
    assert sum(t.k_size for t in tiles) == 65 * 2  # two N tiles
    assert all(t.k_size > 0 for t in tiles)
