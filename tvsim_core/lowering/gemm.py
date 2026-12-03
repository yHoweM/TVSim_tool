"""Lower GEMM operations into output-stationary / weight-stationary PE tiles."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GemmOp:
    """A dense ``M x K`` by ``K x N`` matrix multiplication."""

    op_id: str
    m: int
    n: int
    k: int
    tile_m: int
    tile_n: int
    tile_k: int

    def __post_init__(self) -> None:
        if not self.op_id:
            raise ValueError("op_id must be non-empty")
        if min(self.m, self.n, self.k) <= 0:
            raise ValueError("GEMM dimensions must be positive")
        if min(self.tile_m, self.tile_n, self.tile_k) <= 0:
            raise ValueError("GEMM tile dimensions must be positive")


@dataclass(frozen=True, slots=True)
class GemmTile:
    """One K fold of an output-stationary output tile, or one weight-stationary tile.

    ``dataflow='os'`` (default): ``m_size``/``n_size`` describe the live PE
    rectangle, ``tile_m``/``tile_n`` the physical array pass.  K folds targeting
    the same output rectangle form a completion-token dependency chain.

    ``dataflow='ws'``: weights are stationary in the array.  The array rows hold
    the K dimension (``tile_m``) and columns hold the N dimension (``tile_n``);
    ``m_size`` is the full streaming M batch.  Tiles cover the K x N space, M
    streams in time and is not tiled.  Following the SCALE-Sim weight-stationary
    convention, fill/drain skew is charged against the physical pass dimensions
    even for edge tiles: the pipeline still traverses the array.
    """

    tile_id: str
    parent_op: str
    m_start: int
    n_start: int
    k_start: int
    m_size: int
    n_size: int
    k_size: int
    fold_index: int
    fold_count: int
    tile_m: int
    tile_n: int
    depends_on: tuple[str, ...] = ()
    compressed_fold_count: int = 1
    dataflow: str = "os"
    batch_index: int = 0

    @property
    def completion_token(self) -> str:
        return f"{self.tile_id}.done"

    @property
    def output_tile(self) -> tuple[int, int]:
        return self.m_start, self.n_start

    @property
    def is_final_fold(self) -> bool:
        return self.fold_index + 1 == self.fold_count

    @property
    def macs(self) -> int:
        return self.m_size * self.n_size * self.k_size

    @property
    def fill_cycles(self) -> int:
        # Physical row skew of one array pass, even for edge tiles.
        return self.tile_m - 1

    @property
    def body_cycles(self) -> int:
        # OS: one K position enters each live PE per cycle.
        # WS: M activations stream through the stationary weights per cycle.
        return self.k_size if self.dataflow == "os" else self.m_size

    @property
    def drain_cycles(self) -> int:
        # OS: physical column skew of one array pass.
        # WS: psum accumulates down the K rows (tile_m-1) then drains across N
        # columns (tile_n-1).
        if self.dataflow == "ws":
            return (self.tile_m - 1) + (self.tile_n - 1)
        return self.tile_n - 1

    @property
    def total_cycles(self) -> int:
        return (
            self.compressed_fold_count * (self.fill_cycles + self.drain_cycles)
            + self.body_cycles
        )


def lower_gemm(
    op: GemmOp,
    *,
    aggregate_folds: bool = False,
    coarse: bool = False,
    coarse_partitions: int = 1,
) -> tuple[GemmTile, ...]:
    """Tile ``op`` in M/N/K order using output-stationary accumulation.

    ``aggregate_folds`` collapses all K-folds of one output tile into a single
    tile.  ``coarse`` collapses the entire GEMM into one tile covering the full
    M/N/K rectangle.  These modes preserve total MACs but remove cycle-level
    tiling/dependency detail; they are intended for large real workloads where
    per-tile event simulation is prohibitively expensive.
    """

    if coarse_partitions <= 0:
        raise ValueError("coarse_partitions must be positive")
    if coarse:
        return _lower_gemm_coarse(op, coarse_partitions)
    if aggregate_folds:
        return _lower_gemm_aggregated(op)

    folds = (op.k + op.tile_k - 1) // op.tile_k
    tiles: list[GemmTile] = []
    for m_start in range(0, op.m, op.tile_m):
        m_size = min(op.tile_m, op.m - m_start)
        for n_start in range(0, op.n, op.tile_n):
            n_size = min(op.tile_n, op.n - n_start)
            previous_token: str | None = None
            for fold_index, k_start in enumerate(range(0, op.k, op.tile_k)):
                tile_id = (
                    f"{op.op_id}.m{m_start}.n{n_start}.k{k_start}"
                )
                tile = GemmTile(
                    tile_id=tile_id,
                    parent_op=op.op_id,
                    m_start=m_start,
                    n_start=n_start,
                    k_start=k_start,
                    m_size=m_size,
                    n_size=n_size,
                    k_size=min(op.tile_k, op.k - k_start),
                    fold_index=fold_index,
                    fold_count=folds,
                    tile_m=op.tile_m,
                    tile_n=op.tile_n,
                    depends_on=(() if previous_token is None else (previous_token,)),
                )
                tiles.append(tile)
                previous_token = tile.completion_token
    return tuple(tiles)


def _lower_gemm_coarse(op: GemmOp, partitions: int) -> tuple[GemmTile, ...]:
    """Partition a GEMM into a bounded number of parallel macro tiles.

    Partitions follow the larger output-tile axis so they remain disjoint
    output regions.  Each macro tile retains the full K dimension and charges
    fill/drain once per represented K fold.
    """

    folds = (op.k + op.tile_k - 1) // op.tile_k
    m_tiles = (op.m + op.tile_m - 1) // op.tile_m
    n_tiles = (op.n + op.tile_n - 1) // op.tile_n
    candidates = []
    for row_groups in range(1, min(partitions, m_tiles) + 1):
        column_groups = min(n_tiles, partitions // row_groups)
        group_count = row_groups * column_groups
        shape_imbalance = abs(m_tiles / row_groups - n_tiles / column_groups)
        candidates.append((group_count, -shape_imbalance, row_groups, column_groups))
    _, _, row_groups, column_groups = max(candidates)

    def _axis_ranges(size: int, tile_size: int, groups: int) -> list[tuple[int, int]]:
        axis_tiles = (size + tile_size - 1) // tile_size
        base, remainder = divmod(axis_tiles, groups)
        ranges = []
        tile_offset = 0
        for group in range(groups):
            tile_count = base + (1 if group < remainder else 0)
            start = tile_offset * tile_size
            end = min(size, (tile_offset + tile_count) * tile_size)
            ranges.append((start, end - start))
            tile_offset += tile_count
        return ranges

    m_ranges = _axis_ranges(op.m, op.tile_m, row_groups)
    n_ranges = _axis_ranges(op.n, op.tile_n, column_groups)
    tiles: list[GemmTile] = []
    for partition, ((m_start, m_size), (n_start, n_size)) in enumerate(
        (m_range, n_range) for m_range in m_ranges for n_range in n_ranges
    ):
        tiles.append(
            GemmTile(
                tile_id=f"{op.op_id}.coarse.p{partition}",
                parent_op=op.op_id,
                m_start=m_start,
                n_start=n_start,
                k_start=0,
                m_size=m_size,
                n_size=n_size,
                k_size=op.k,
                fold_index=0,
                fold_count=1,
                tile_m=op.tile_m,
                tile_n=op.tile_n,
                depends_on=(),
                compressed_fold_count=folds,
            )
        )
    return tuple(tiles)


def lower_gemm_k_partition(op: GemmOp, partitions: int) -> tuple[GemmTile, ...]:
    """K-partition macro tiles matching the per-core partial-sum dataflow.

    Every 64x64 output rectangle is split into ``partitions`` independent K
    slices, one per core.  Each slice charges its own K folds and produces an
    FP32 partial output; downstream reduction waits for all slice tokens.
    Unlike ``_lower_gemm_coarse`` this does not collapse the full K dimension
    into small-N, low-utilization output-only macros.
    """
    if partitions <= 0:
        raise ValueError("partitions must be positive")
    tiles: list[GemmTile] = []
    for m_start in range(0, op.m, op.tile_m):
        m_size = min(op.tile_m, op.m - m_start)
        for n_start in range(0, op.n, op.tile_n):
            n_size = min(op.tile_n, op.n - n_start)
            k_base, k_rem = divmod(op.k, partitions)
            k_start = 0
            for part in range(partitions):
                k_size = k_base + (1 if part < k_rem else 0)
                if k_size <= 0:
                    continue
                tiles.append(
                    GemmTile(
                        tile_id=f"{op.op_id}.m{m_start}.n{n_start}.kp{part}",
                        parent_op=op.op_id,
                        m_start=m_start,
                        n_start=n_start,
                        k_start=k_start,
                        m_size=m_size,
                        n_size=n_size,
                        k_size=k_size,
                        fold_index=part,
                        fold_count=partitions,
                        tile_m=op.tile_m,
                        tile_n=op.tile_n,
                        depends_on=(),
                        compressed_fold_count=(k_size + op.tile_k - 1) // op.tile_k,
                    )
                )
                k_start += k_size
    return tuple(tiles)


def _lower_gemm_aggregated(op: GemmOp) -> tuple[GemmTile, ...]:
    """One tile per output rectangle, executing the full K dimension at once."""

    folds = (op.k + op.tile_k - 1) // op.tile_k
    tiles: list[GemmTile] = []
    for m_start in range(0, op.m, op.tile_m):
        m_size = min(op.tile_m, op.m - m_start)
        for n_start in range(0, op.n, op.tile_n):
            n_size = min(op.tile_n, op.n - n_start)
            tile_id = f"{op.op_id}.m{m_start}.n{n_start}.k0"
            tiles.append(
                GemmTile(
                    tile_id=tile_id,
                    parent_op=op.op_id,
                    m_start=m_start,
                    n_start=n_start,
                    k_start=0,
                    m_size=m_size,
                    n_size=n_size,
                    k_size=op.k,
                    fold_index=0,
                    fold_count=1,
                    tile_m=op.tile_m,
                    tile_n=op.tile_n,
                    depends_on=(),
                    compressed_fold_count=folds,
                )
            )
    return tuple(tiles)


def lower_output_stationary_gemm(
    op_id: str,
    m: int,
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    *,
    aggregate_folds: bool = False,
    coarse: bool = False,
    coarse_partitions: int = 1,
) -> tuple[GemmTile, ...]:
    """Convenience wrapper for callers that do not need to retain ``GemmOp``."""

    return lower_gemm(
        GemmOp(op_id, m, n, k, tile_m, tile_n, tile_k),
        aggregate_folds=aggregate_folds,
        coarse=coarse,
        coarse_partitions=coarse_partitions,
    )


def lower_weight_stationary_gemm(
    op_id: str,
    m: int,
    n: int,
    k: int,
    tile_k: int,
    tile_n: int,
    *,
    aggregate_folds: bool = False,
    coarse: bool = False,
) -> tuple[GemmTile, ...]:
    """Tile a GEMM for a weight-stationary PE array.

    The array rows hold the K dimension (``tile_k``) and columns hold the N
    dimension (``tile_n``); M streams in time and is not tiled across the
    array.  Tiles therefore cover the K x N space, with ``m_size`` carrying the
    full streaming batch for MAC accounting.  Fill/drain skew is charged at
    the physical ``tile_k``/``tile_n`` even on edge tiles, matching SCALE-Sim's
    weight-stationary convention.
    """

    if min(m, n, k, tile_k, tile_n) <= 0:
        raise ValueError("GEMM and tile dimensions must be positive")
    if not op_id:
        raise ValueError("op_id must be non-empty")

    if coarse:
        return (
            GemmTile(
                tile_id=f"{op_id}.coarse",
                parent_op=op_id,
                m_start=0,
                n_start=0,
                k_start=0,
                m_size=m,
                n_size=n,
                k_size=k,
                fold_index=0,
                fold_count=1,
                tile_m=k,
                tile_n=n,
                depends_on=(),
                compressed_fold_count=1,
                dataflow="ws",
            ),
        )

    if aggregate_folds:
        tiles: list[GemmTile] = []
        for k_start in range(0, k, tile_k):
            for n_start in range(0, n, tile_n):
                tile_id = f"{op_id}.k{k_start}.n{n_start}"
                tiles.append(
                    GemmTile(
                        tile_id=tile_id,
                        parent_op=op_id,
                        m_start=0,
                        n_start=n_start,
                        k_start=k_start,
                        m_size=m,
                        n_size=min(tile_n, n - n_start),
                        k_size=min(tile_k, k - k_start),
                        fold_index=0,
                        fold_count=1,
                        tile_m=tile_k,
                        tile_n=tile_n,
                        depends_on=(),
                        compressed_fold_count=1,
                        dataflow="ws",
                    )
                )
        return tuple(tiles)

    tiles: list[GemmTile] = []
    idx = 0
    total = (k + tile_k - 1) // tile_k * ((n + tile_n - 1) // tile_n)
    for k_start in range(0, k, tile_k):
        for n_start in range(0, n, tile_n):
            tile_id = f"{op_id}.k{k_start}.n{n_start}"
            tiles.append(
                GemmTile(
                    tile_id=tile_id,
                    parent_op=op_id,
                    m_start=0,
                    n_start=n_start,
                    k_start=k_start,
                    m_size=m,
                    n_size=min(tile_n, n - n_start),
                    k_size=min(tile_k, k - k_start),
                    fold_index=idx,
                    fold_count=total,
                    tile_m=tile_k,
                    tile_n=tile_n,
                    depends_on=(),
                    compressed_fold_count=1,
                    dataflow="ws",
                )
            )
            idx += 1
    return tuple(tiles)
