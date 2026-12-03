"""Unified input configuration loader for TVSim.

TVSim supports two categories of input files under ``tvsim_core/inputs/``:

- ``hardware_config/*.json`` — architecture/SoC parameters (PE, vector, SRAM,
  NoC, memory backends, energy reference table).
- ``AIworkload_config/*.json`` — workload parameters (model dimensions,
  precision policy, attention backend, Cache-DiT schedule, op/step templates).

The loader returns frozen dataclasses and provides conversion helpers for the
existing ``WanConfig``, ``WanExecutionConfig``, ``TinyDiTConfig``,
``LoweringConfig``, and ``CacheDiTConfig`` objects.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


_PACKAGE = Path(__file__).resolve().parent
_HARDWARE_DIR = _PACKAGE / "hardware_config"
_WORKLOAD_DIR = _PACKAGE / "AIworkload_config"


def _load_json(directory: Path, name: str) -> dict[str, Any]:
    if not name.endswith(".json"):
        name = f"{name}.json"
    path = directory / name
    if not path.exists():
        raise FileNotFoundError(f"TVSim input config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"top level of {path} must be a JSON object")
    return data


@dataclass(frozen=True)
class Provenance:
    """Parameter provenance metadata."""

    source: str
    notes: str = ""
    confidential: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Provenance":
        return cls(
            source=str(data.get("source", "unknown")),
            notes=str(data.get("notes", "")),
            confidential=bool(data.get("confidential", False)),
        )


@dataclass(frozen=True)
class PrecisionPolicy:
    """W/A/KV/residual dtype policy and byte widths."""

    weight: str
    weight_storage: str
    gemm_compute: str
    activation: str
    kv_cache: str
    norm_residual: str
    bytes_per_elem: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PrecisionPolicy":
        return cls(
            weight=str(data.get("weight", "bf16")),
            weight_storage=str(data.get("weight_storage", data.get("weight", "bf16"))),
            gemm_compute=str(data.get("gemm_compute", data.get("activation", "bf16"))),
            activation=str(data.get("activation", "bf16")),
            kv_cache=str(data.get("kv_cache", "bf16")),
            norm_residual=str(data.get("norm_residual", "bf16")),
            bytes_per_elem=dict(data.get("bytes_per_elem", {})),
        )

    def bytes_for(self, name: str) -> int:
        return self.bytes_per_elem.get(name, {"int8": 1, "fp8": 1, "bf16": 2, "fp16": 2, "fp32": 4}.get(name, 2))


@dataclass(frozen=True)
class MemoryBackendConfig:
    """Memory backend selection and parameters."""

    backend: str  # fixed, ramulator2, bandwidth_modeled
    technology: str | None = None
    interface: str | None = None
    latency_ps: int = 0
    sequential_read_latency_ps: int | None = None
    random_read_latency_ps: int | None = None
    bandwidth_gbs: float | None = None
    read_bandwidth_gbs: float | None = None
    write_bandwidth_gbs: float | None = None
    bandwidth_semantics: str | None = None
    write_path: str | None = None
    write_bandwidth_status: str | None = None
    max_outstanding: int = 1
    ramulator_profile: str | None = None
    proxy: bool = False
    capacity_gb: float | None = None
    layers: int | None = None
    layer_gb: float | None = None
    channels: int | None = None
    channel_width_bits: int | None = None
    logical_regions: tuple[str, ...] = ()
    logical_channels: int | None = None
    capacity_gb_per_channel: float | None = None
    read_bandwidth_gbs_per_channel: float | None = None
    read_mostly: bool = False
    ping_pong: bool | str | None = None
    capacity_gib_preferred: float | None = None
    capacity_gib_max: float | None = None
    max_device_count: int | None = None
    page_size_bytes: int | None = None
    blocks_per_plane: int | None = None
    planes: int | None = None
    endurance_pe_cycles: int | None = None
    direct_to_local_sram: bool = False
    destination: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MemoryBackendConfig":
        return cls(
            backend=str(data.get("backend", "fixed")),
            technology=data.get("technology"),
            interface=data.get("interface"),
            latency_ps=int(data.get("latency_ps", 0)),
            sequential_read_latency_ps=(
                int(data["sequential_read_latency_ps"])
                if "sequential_read_latency_ps" in data
                else None
            ),
            random_read_latency_ps=(
                int(data["random_read_latency_ps"])
                if "random_read_latency_ps" in data
                else None
            ),
            bandwidth_gbs=float(data["bandwidth_gbs"]) if "bandwidth_gbs" in data else None,
            read_bandwidth_gbs=(
                float(data["read_bandwidth_gbs"])
                if data.get("read_bandwidth_gbs") is not None
                else (
                    float(data["bandwidth_gbs"])
                    if data.get("bandwidth_gbs") is not None
                    else None
                )
            ),
            write_bandwidth_gbs=(
                float(data["write_bandwidth_gbs"])
                if data.get("write_bandwidth_gbs") is not None
                else None
            ),
            bandwidth_semantics=data.get("bandwidth_semantics"),
            write_path=data.get("write_path"),
            write_bandwidth_status=data.get("write_bandwidth_status"),
            max_outstanding=int(data.get("max_outstanding", 1)),
            ramulator_profile=data.get("ramulator_profile"),
            proxy=bool(data.get("proxy", False)),
            capacity_gb=float(data["capacity_gb"]) if "capacity_gb" in data else None,
            layers=int(data["layers"]) if "layers" in data else None,
            layer_gb=float(data["layer_gb"]) if "layer_gb" in data else None,
            channels=int(data["channels"]) if "channels" in data else None,
            channel_width_bits=(
                int(data["channel_width_bits"])
                if "channel_width_bits" in data
                else None
            ),
            logical_regions=tuple(str(x) for x in data.get("logical_regions", ())),
            logical_channels=(
                int(data["logical_channels"])
                if "logical_channels" in data
                else None
            ),
            capacity_gb_per_channel=(
                float(data["capacity_gb_per_channel"])
                if "capacity_gb_per_channel" in data
                else None
            ),
            read_bandwidth_gbs_per_channel=(
                float(data["read_bandwidth_gbs_per_channel"])
                if "read_bandwidth_gbs_per_channel" in data
                else None
            ),
            read_mostly=bool(data.get("read_mostly", False)),
            ping_pong=data.get("ping_pong"),
            capacity_gib_preferred=(
                float(data["capacity_gib_preferred"])
                if "capacity_gib_preferred" in data
                else None
            ),
            capacity_gib_max=(
                float(data["capacity_gib_max"])
                if "capacity_gib_max" in data
                else None
            ),
            max_device_count=(
                int(data["max_device_count"])
                if "max_device_count" in data
                else None
            ),
            page_size_bytes=(
                int(data["page_size_bytes"])
                if "page_size_bytes" in data
                else None
            ),
            blocks_per_plane=(
                int(data["blocks_per_plane"])
                if "blocks_per_plane" in data
                else None
            ),
            planes=int(data["planes"]) if "planes" in data else None,
            endurance_pe_cycles=(
                int(data["endurance_pe_cycles"])
                if "endurance_pe_cycles" in data
                else None
            ),
            direct_to_local_sram=bool(data.get("direct_to_local_sram", False)),
            destination=data.get("destination"),
        )


@dataclass(frozen=True)
class EnergyConfig:
    """Energy reference-table selection and per-component overrides."""

    ert_profile: str = "public_ert"
    ert_applicable: bool = True
    mac_pj_per_op: dict[str, float] = field(default_factory=dict)
    # D-engine (MAC-tree GEMV) per-MAC energy, PD-separated profiles only;
    # empty on homogeneous profiles.
    d_engine_mac_pj_per_op: dict[str, float] = field(default_factory=dict)
    vector_op_pj_per_instr: dict[str, float] = field(default_factory=dict)
    vector_rf_pj_per_byte: dict[str, float] = field(default_factory=dict)
    sram_pj_per_byte: dict[str, float] = field(default_factory=dict)
    memory_pj_per_byte: dict[str, float] = field(default_factory=dict)
    # On-chip NoC transfer energy (PD profiles, stage P-F); 0 = unset.
    noc_pj_per_byte: float = 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnergyConfig":
        return cls(
            ert_profile=str(data.get("ert_profile", "public_ert")),
            ert_applicable=bool(data.get("ert_applicable", True)),
            mac_pj_per_op=dict(data.get("mac_pj_per_op", {})),
            d_engine_mac_pj_per_op=dict(data.get("d_engine_mac_pj_per_op", {})),
            vector_op_pj_per_instr=dict(data.get("vector_op_pj_per_instr", {})),
            vector_rf_pj_per_byte=dict(data.get("vector_rf_pj_per_byte", {})),
            sram_pj_per_byte=dict(data.get("sram_pj_per_byte", {})),
            memory_pj_per_byte=dict(data.get("memory_pj_per_byte", {})),
            noc_pj_per_byte=float(_extract_value(data.get("noc_pj_per_byte"), 0.0)),
        )


def _extract_value(value: Any, default: Any = None) -> Any:
    """Unwrap a provenance dict (``{"value": x, ...}``) or return the value."""
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    if value is None and default is not None:
        return default
    return value


@dataclass(frozen=True)
class HardwareConfig:
    """Complete hardware configuration for one TVSim target."""

    schema_version: str
    profile_name: str
    provenance: Provenance
    clock_hz: float
    compute: dict[str, Any]
    sram: dict[str, Any]
    noc: dict[str, Any]
    memory: dict[str, MemoryBackendConfig]
    energy: EnergyConfig
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HardwareConfig":
        clock = dict(data.get("clock", {}))
        memory = {
            str(k): MemoryBackendConfig.from_dict(v)
            for k, v in data.get("memory", {}).items()
        }
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            profile_name=str(data.get("profile_name", "unknown")),
            provenance=Provenance.from_dict(data.get("provenance", {})),
            clock_hz=float(_extract_value(clock.get("hz"), 1e9)),
            compute=dict(data.get("compute", {})),
            sram=dict(data.get("sram", {})),
            noc=dict(data.get("noc", {})),
            memory=memory,
            energy=EnergyConfig.from_dict(data.get("energy", {})),
            raw=dict(data),
        )

    @property
    def cores(self) -> int:
        return int(_extract_value(self.compute.get("cores"), 1))

    @property
    def array_rows(self) -> int:
        return int(_extract_value(self.compute.get("array_rows"), 64))

    @property
    def array_cols(self) -> int:
        return int(_extract_value(self.compute.get("array_cols"), 64))

    @property
    def mac_per_pe_cycle(self) -> int:
        return int(_extract_value(self.compute.get("mac_per_pe_cycle"), 1))

    @property
    def p_arrays_per_core(self) -> int:
        """Number of independent 64x64 P arrays per core (default 1)."""
        p_engine = self.compute.get("p_engine", {})
        return int(_extract_value(p_engine.get("array_count"), 1))

    # ---- PD-separated organization (dram3d_stack_pd) ----

    @property
    def pd_separated(self) -> bool:
        return self.compute.get("organization") == "pd_separated_per_core"

    @property
    def d_engine_mac_lanes_per_core(self) -> int:
        """D-engine MAC-tree width (MAC/cycle); 0 on homogeneous profiles."""
        d_engine = self.compute.get("d_engine", {})
        return int(_extract_value(d_engine.get("mac_lanes_total"), 0))

    @property
    def d_engine_pipeline_latency_cycles(self) -> int:
        """Fully pipelined MAC-tree result latency; 6 is the synthetic
        64-lane-tree fallback, and PD profiles declare it explicitly."""
        d_engine = self.compute.get("d_engine", {})
        return int(_extract_value(d_engine.get("pipeline_latency_cycles"), 6))

    @property
    def routing_m_threshold(self) -> int:
        """M <= threshold routes a matmul to the D engine (PD profiles)."""
        routing = self.compute.get("routing", {})
        return int(_extract_value(routing.get("m_threshold"), 16))

    @property
    def routing_m_blk(self) -> int:
        """M-block size of the K-partition prefill dataflow (G8); P-routed
        weight DRAM reads amplify by ceil(M / m_blk).  0 = unset."""
        routing = self.compute.get("routing", {})
        return int(_extract_value(routing.get("m_blk"), 0))

    @property
    def pd_concurrency(self) -> bool:
        return bool(
            _extract_value(self.compute.get("pd_concurrency"), False)
        )

    @property
    def p_scratchpad_capacity_bytes(self) -> int:
        sp = self.sram.get("p_scratchpad", {})
        return int(_extract_value(sp.get("kb_per_core"), 512)) * 1024

    @property
    def p_scratchpad_bandwidth_gbs_per_core(self) -> float:
        sp = self.sram.get("p_scratchpad", {})
        return float(_extract_value(sp.get("read_bandwidth_gbs_per_core"), 512))

    @property
    def p_scratchpad_latency_ps(self) -> int:
        sp = self.sram.get("p_scratchpad", {})
        return int(_extract_value(sp.get("read_latency_ps"), 307))

    @property
    def p_scratchpad_max_outstanding(self) -> int:
        sp = self.sram.get("p_scratchpad", {})
        return int(_extract_value(sp.get("max_outstanding"), 128))

    @property
    def vertical_channels_per_core(self) -> int:
        # memory.* is parsed into MemoryBackendConfig objects; the vertical
        # channel bundle spec lives in the raw memory.dram3d section.
        dram = self.raw.get("memory", {}).get("dram3d", {})
        if not isinstance(dram, dict):
            return 0
        bundles = dram.get("vertical_bundles", {})
        if not isinstance(bundles, dict):
            return 0
        return int(bundles.get("channels_per_core", 0))

    @property
    def total_mac_per_cycle(self) -> int:
        return self.cores * self.array_rows * self.array_cols * self.mac_per_pe_cycle

    @property
    def local_sram_kb(self) -> int:
        local = self.sram.get("local", {})
        return int(_extract_value(local.get("kb_per_core"), 256))

    @property
    def local_sram_banks(self) -> int:
        local = self.sram.get("local", {})
        return int(_extract_value(local.get("banks"), 4))

    @property
    def local_sram_capacity_bytes(self) -> int:
        return self.local_sram_kb * 1024

    @property
    def local_sram_interleave_bytes(self) -> int:
        local = self.sram.get("local", {})
        return int(_extract_value(local.get("interleave_bytes"), 16384))

    @property
    def local_sram_read_latency_ps(self) -> int:
        local = self.sram.get("local", {})
        # GPU/proxy profiles without a local latency use one quarter of their
        # global-SRAM latency; calibrated ASIC profiles declare it explicitly.
        v = local.get("read_latency_ps")
        if v is None:
            return max(1, self.global_sram_read_latency_ps // 4)
        return int(_extract_value(v, max(1, self.global_sram_read_latency_ps // 4)))

    @property
    def local_sram_write_latency_ps(self) -> int:
        local = self.sram.get("local", {})
        v = local.get("write_latency_ps")
        if v is None:
            return max(1, self.global_sram_write_latency_ps // 4)
        return int(_extract_value(v, max(1, self.global_sram_write_latency_ps // 4)))

    @property
    def local_sram_read_bandwidth_gbs_per_core(self) -> float:
        local = self.sram.get("local", {})
        return float(
            _extract_value(local.get("read_bandwidth_gbs_per_core"), 256)
        )

    @property
    def on_chip_sram_total_mb(self) -> int:
        return int(_extract_value(self.sram.get("on_chip_total_mb"), 40))

    # --- cluster weight buffer (dedicated per-cluster weight landing SRAM) ---
    @property
    def _cwb(self) -> dict[str, Any]:
        """Cluster-weight-buffer sub-dict; tolerates an explicit JSON null."""
        cwb = self.sram.get("cluster_weight_buffer")
        return cwb if isinstance(cwb, dict) else {}

    @property
    def cluster_weight_buffer_count(self) -> int:
        return int(_extract_value(self._cwb.get("count"), 0))

    @property
    def cluster_weight_buffer_capacity_bytes(self) -> int:
        # The event model uses one aggregate resource with the total physical
        # capacity across clusters. Zero disables the resource.
        if not self.has_cluster_weight_buffer:
            return 0
        kb = int(_extract_value(self._cwb.get("capacity_kb_each"), 512))
        return self.cluster_weight_buffer_count * kb * 1024

    @property
    def cluster_weight_buffer_banks(self) -> int:
        banks_each = int(_extract_value(self._cwb.get("banks_each"), 4))
        return self.cluster_weight_buffer_count * banks_each

    @property
    def cluster_weight_buffer_interleave_bytes(self) -> int:
        return int(_extract_value(self._cwb.get("interleave_bytes"), 16384))

    @property
    def has_cluster_weight_buffer(self) -> bool:
        return self.cluster_weight_buffer_count > 0

    @property
    def hb_wmem_direct_to_local_sram(self) -> bool:
        """True when HB-WMEM weights feed per-core local SRAM directly."""
        hb = self.memory.get("hb_wmem")
        if hb is not None and bool(getattr(hb, "proxy", False)):
            raw_hb = self.raw.get("memory", {}).get("hb_wmem", {})
            if isinstance(raw_hb, dict) and raw_hb.get("direct_to_local_sram"):
                return True
        local = self.sram.get("local", {})
        return bool(local.get("hb_wmem_direct_connection", False))

    @property
    def cluster_weight_buffer_count(self) -> int:
        buffer = self.sram.get("cluster_weight_buffer") or {}
        return int(_extract_value(buffer.get("count"), 0))

    @property
    def cluster_weight_buffer_capacity_kb_each(self) -> int:
        buffer = self.sram.get("cluster_weight_buffer") or {}
        return int(_extract_value(buffer.get("capacity_kb_each"), 0))

    @property
    def cluster_weight_buffer_banks_each(self) -> int:
        buffer = self.sram.get("cluster_weight_buffer") or {}
        return int(_extract_value(buffer.get("banks_each"), 0))

    @property
    def cluster_weight_buffer_read_bandwidth_gbs_each(self) -> float:
        buffer = self.sram.get("cluster_weight_buffer") or {}
        return float(_extract_value(buffer.get("read_bandwidth_gbs_each"), 0))

    @property
    def cluster_weight_buffer_vertical_write_bandwidth_gbs_each(self) -> float:
        buffer = self.sram.get("cluster_weight_buffer") or {}
        return float(
            _extract_value(buffer.get("vertical_write_bandwidth_gbs_each"), 0)
        )

    @property
    def global_sram_mb(self) -> int:
        global_sram = self.sram.get("global", {})
        return int(_extract_value(global_sram.get("capacity_mb"), 40))

    @property
    def global_sram_logical_groups(self) -> tuple[str, ...]:
        global_sram = self.sram.get("global", {})
        return tuple(str(x) for x in global_sram.get("logical_groups", ()))

    @property
    def global_sram_physical_subbanks(self) -> int:
        global_sram = self.sram.get("global", {})
        return int(_extract_value(global_sram.get("physical_subbanks"), 0))

    @property
    def global_sram_read_latency_ps(self) -> int:
        global_sram = self.sram.get("global", {})
        return int(_extract_value(global_sram.get("read_latency_ps"), 1000))

    @property
    def global_sram_write_latency_ps(self) -> int:
        global_sram = self.sram.get("global", {})
        return int(_extract_value(global_sram.get("write_latency_ps"), 1000))

    @property
    def global_sram_bandwidth_bytes_per_ps(self) -> float:
        global_sram = self.sram.get("global", {})
        gbps = float(_extract_value(global_sram.get("peak_bw_gbs"), 1024))
        # GB/s -> bytes/ps
        return gbps / 1e3

    @property
    def global_sram_max_outstanding(self) -> int:
        global_sram = self.sram.get("global", {})
        return int(_extract_value(global_sram.get("max_outstanding"), 128))

    def memory_backend(self, space: str) -> MemoryBackendConfig:
        return self.memory.get(space, MemoryBackendConfig("fixed"))

    def to_wan_execution_config(
        self,
        *,
        tile_m: int | None = None,
        tile_n: int | None = None,
        tile_k: int | None = None,
        vector_chunk: int | None = None,
        schedule_pattern: str = "WHM",
        warmup_steps: int = 1,
        fn_blocks: int = 1,
    ) -> "WanExecutionConfig":
        """Build a ``WanExecutionConfig`` from this hardware profile.

        Tile sizes default to the PE array geometry unless overridden.
        """
        from tvsim_core.dispatch.dispatcher import WanExecutionConfig

        lpddr = self.memory_backend("lpddr5")
        hb_wmem = self.memory_backend("hb_wmem")
        return WanExecutionConfig(
            tile_m=tile_m or self.array_rows,
            tile_n=tile_n or self.array_cols,
            tile_k=tile_k or self.array_cols,
            vector_chunk=vector_chunk or 512,
            cycle_ps=int(1e12 / self.clock_hz),
            lpddr5_backend=lpddr.backend,
            hb_wmem_backend=hb_wmem.backend,
            memory_latency_ps=lpddr.latency_ps,
            hb_wmem_latency_ps=hb_wmem.latency_ps,
            lpddr5_bandwidth_bytes_per_ps=(lpddr.bandwidth_gbs or 6.4) / 1e3,
            hb_wmem_bandwidth_bytes_per_ps=(hb_wmem.read_bandwidth_gbs or 100.0) / 1e3,
            max_outstanding=lpddr.max_outstanding,
            sram_capacity_bytes=self.global_sram_mb * 1024 * 1024,
            sram_bandwidth_bytes_per_ps=self.global_sram_bandwidth_bytes_per_ps,
            sram_read_latency_ps=self.global_sram_read_latency_ps,
            sram_write_latency_ps=self.global_sram_write_latency_ps,
            sram_max_outstanding=self.global_sram_max_outstanding,
            local_sram_capacity_bytes=self.local_sram_capacity_bytes,
            local_sram_banks=self.local_sram_banks,
            local_sram_interleave_bytes=self.local_sram_interleave_bytes,
            cluster_weight_buffer_capacity_bytes=self.cluster_weight_buffer_capacity_bytes,
            cluster_weight_buffer_banks=self.cluster_weight_buffer_banks,
            cluster_weight_buffer_interleave_bytes=self.cluster_weight_buffer_interleave_bytes,
            hb_wmem_direct_to_local_sram=self.hb_wmem_direct_to_local_sram,
            schedule_pattern=schedule_pattern,
            warmup_steps=warmup_steps,
            fn_blocks=fn_blocks,
            shared_lpddr5_2d=(hb_wmem.capacity_gb or 0) == 0,
            lpddr5_capacity_bytes=(
                int(lpddr.capacity_gb * 1e9)
                if lpddr.capacity_gb is not None
                else None
            ),
        )


@dataclass(frozen=True)
class AttentionConfig:
    """Attention backend and tiling configuration."""

    backend: str = "materialized"
    attn_kv_tile: int = 64
    qk_dtype: str = "bf16"
    pv_dtype: str = "bf16"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AttentionConfig":
        return cls(
            backend=str(data.get("backend", "materialized")),
            attn_kv_tile=int(data.get("attn_kv_tile", 64)),
            qk_dtype=str(data.get("qk_dtype", "bf16")),
            pv_dtype=str(data.get("pv_dtype", "bf16")),
        )


@dataclass(frozen=True)
class CacheDiTConfigData:
    """Cache-DiT control parameters."""

    enabled: bool
    cache_threshold: float
    fn_blocks: int
    warmup_steps: int
    max_continuous_cached_steps: int
    schedule_pattern: str
    state_storage: dict[str, Any]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CacheDiTConfigData":
        return cls(
            enabled=bool(data.get("enabled", False)),
            cache_threshold=float(data.get("cache_threshold", 0.0)),
            fn_blocks=int(data.get("fn_blocks", 1)),
            warmup_steps=int(data.get("warmup_steps", 1)),
            max_continuous_cached_steps=int(data.get("max_continuous_cached_steps", 6)),
            schedule_pattern=str(data.get("schedule_pattern", "WHM")),
            state_storage=dict(data.get("state_storage", {})),
        )


@dataclass(frozen=True)
class AIWorkloadConfig:
    """Complete AI workload configuration for one TVSim run."""

    schema_version: str
    profile_name: str
    model: dict[str, Any]
    precision: PrecisionPolicy
    attention: AttentionConfig
    cachedit: CacheDiTConfigData
    op_templates: dict[str, Any]
    step_templates: dict[str, Any]
    notes: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AIWorkloadConfig":
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            profile_name=str(data.get("profile_name", "unknown")),
            model=dict(data.get("model", {})),
            precision=PrecisionPolicy.from_dict(data.get("precision", {})),
            attention=AttentionConfig.from_dict(data.get("attention", {})),
            cachedit=CacheDiTConfigData.from_dict(data.get("cachedit", {})),
            op_templates=dict(data.get("op_templates", {})),
            step_templates=dict(data.get("step_templates", {})),
            notes=tuple(str(n) for n in data.get("notes", [])),
            raw=dict(data),
        )

    @property
    def visual_tokens(self) -> int:
        return int(self.model.get("visual_tokens", self.model.get("l_tokens", 0)))

    @property
    def hidden_dim(self) -> int:
        return int(self.model.get("hidden_dim", self.model.get("hidden", 0)))

    @property
    def heads(self) -> int:
        return int(self.model.get("heads", 1))

    @property
    def head_dim(self) -> int:
        return int(self.model.get("head_dim", self.hidden_dim // max(1, self.heads)))

    @property
    def ffn_dim(self) -> int:
        return int(self.model.get("ffn_dim", self.model.get("ffn_hidden", 0)))

    @property
    def text_len(self) -> int:
        return int(self.model.get("text_len", 0))

    @property
    def blocks(self) -> int:
        return int(self.model.get("blocks", 1))

    @property
    def cfg_branches(self) -> int:
        return int(self.model.get("cfg_branches", 1))

    @property
    def denoise_steps(self) -> int:
        return int(self.model.get("denoise_steps", len(self.cachedit.schedule_pattern)))

    @property
    def weight_footprint_gb(self) -> float:
        return float(self.model.get("weight_footprint_gb", 0.0))

    @property
    def dtype(self) -> str:
        return self.precision.norm_residual

    @property
    def text_dim(self) -> int:
        return int(self.model.get("text_dim", self.hidden_dim))

    def to_wan_config(self) -> "WanConfig":
        """Build a ``WanConfig`` from this workload profile.

        Raises ``ValueError`` if the profile is not a Wan-style workload
        (e.g. tiny DiT fixtures without text dimensions).
        """
        from tvsim_core.ir_generator.wan import WanConfig

        if self.text_len <= 0 or self.text_dim <= 0:
            raise ValueError(
                f"profile {self.profile_name!r} is not a Wan workload: "
                "text_len and text_dim must be positive"
            )
        return WanConfig(
            model_name=str(self.model.get("name", "unknown")),
            visual_tokens=self.visual_tokens,
            hidden=self.hidden_dim,
            heads=self.heads,
            head_dim=self.head_dim,
            ffn_hidden=self.ffn_dim,
            blocks=self.blocks,
            text_len=self.text_len,
            text_dim=self.text_dim,
            cfg_branches=self.cfg_branches,
            dtype=self.dtype,
            gemm_compute_dtype=self.precision.gemm_compute,
            weight_storage_dtype=self.precision.weight_storage,
            activation_dtype=self.precision.activation,
            kv_cache_dtype=self.precision.kv_cache,
            attention_backend=self.attention.backend,
            attention_qk_dtype=self.attention.qk_dtype,
            attention_pv_dtype=self.attention.pv_dtype,
        )

    def to_tiny_dit_config(self, hardware: HardwareConfig | None = None) -> "TinyDiTConfig":
        """Build a ``TinyDiTConfig`` from this workload profile.

        If the profile contains a ``hardware`` section it is used for tile
        sizes and cycle parameters; otherwise ``hardware`` must be supplied.
        """
        from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig

        embedded = self.raw.get("hardware", {})
        if embedded:
            hw = embedded
        elif hardware is not None:
            hw = {
                "tile_m": hardware.array_rows,
                "tile_n": hardware.array_cols,
                "tile_k": hardware.array_cols,
                "vector_chunk": 512,
                "cycle_ps": int(1e12 / hardware.clock_hz),
                "memory_latency_ps": hardware.memory_backend("lpddr5").latency_ps,
            }
        else:
            raise ValueError(
                f"profile {self.profile_name!r} needs a hardware section or a HardwareConfig"
            )

        return TinyDiTConfig(
            tokens=self.visual_tokens,
            hidden=self.hidden_dim,
            heads=self.heads,
            blocks=self.blocks,
            cfg_branches=self.cfg_branches,
            ffn_hidden=self.ffn_dim,
            dtype=self.dtype,
            schedule_pattern=self.cachedit.schedule_pattern,
            warmup_steps=self.cachedit.warmup_steps,
            fn_blocks=self.cachedit.fn_blocks,
            tile_m=int(hw["tile_m"]),
            tile_n=int(hw["tile_n"]),
            tile_k=int(hw["tile_k"]),
            vector_chunk=int(hw["vector_chunk"]),
            cycle_ps=int(hw["cycle_ps"]),
            memory_latency_ps=int(hw["memory_latency_ps"]),
        )

    def to_cache_dit_config(self) -> "CacheDiTConfig":
        """Build a ``CacheDiTConfig`` from this workload profile."""
        from tvsim_core.dispatch.cache_dit import CacheDiTConfig

        return CacheDiTConfig(
            warmup_steps=self.cachedit.warmup_steps,
            fn_blocks=self.cachedit.fn_blocks,
            total_blocks=self.blocks,
            max_continuous_hits=self.cachedit.max_continuous_cached_steps,
        )


def load_hardware_config(name: str, *, target: str | None = None) -> HardwareConfig:
    """Load a hardware profile, optionally selecting the preserved Wan profile set."""
    if target not in {None, "tvsim1_wan", "tvsim2_qwen35"}:
        raise ValueError(f"unknown hardware target {target!r}")
    directory = _HARDWARE_DIR / "tvsim1_wan" if target == "tvsim1_wan" else _HARDWARE_DIR
    return HardwareConfig.from_dict(_load_json(directory, name))


def load_ai_workload_config(name: str) -> AIWorkloadConfig:
    """Load an AI workload config by basename (with or without ``.json``)."""
    return AIWorkloadConfig.from_dict(_load_json(_WORKLOAD_DIR, name))


def list_hardware_configs() -> list[str]:
    """Return available hardware config basenames."""
    return sorted(p.stem for p in _HARDWARE_DIR.glob("*.json"))


def list_ai_workload_configs() -> list[str]:
    """Return available AI workload config basenames."""
    return sorted(p.stem for p in _WORKLOAD_DIR.glob("*.json"))


__all__ = [
    "AIWorkloadConfig",
    "AttentionConfig",
    "CacheDiTConfigData",
    "EnergyConfig",
    "HardwareConfig",
    "MemoryBackendConfig",
    "PrecisionPolicy",
    "Provenance",
    "load_ai_workload_config",
    "load_hardware_config",
    "list_ai_workload_configs",
    "list_hardware_configs",
]
