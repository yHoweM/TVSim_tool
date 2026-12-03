"""DSE-81 HotSpot floorplan / power-trace generation (Step C of the 2026-10-22
spacing -> density -> thermal -> design-point flow).

Per (config, spacing factor f, workload) this module renders a complete
HotSpot input set (lcf + per-layer flp + hotspot.config + ptrace) whose
geometry and powers are derived from:

- ``dse81_area_energy.json`` v2 (per-core content areas, five-component
  energy ledger, analytic first-order makespan), and
- ``ThermalRCConfig`` material/cooling parameters via the existing
  ``generate_configs`` helpers (paired-model discipline: no new thermal
  parameters; r_convec = 1/(HTC * outline_area) follows the bridge rule).

Floorplan (documented assumptions):
- die outline = content * f^2, square; DRAM dies and HB layers are single
  full-outline blocks (existing bridge practice);
- logic die: bottom band = MC+PCIe (48.34 mm^2 of the 62.23 fixed), top
  band = NoC+HB pads (13.89 mm^2); the middle region holds a 4x4 core
  grid; each core keeps its CONTENT size sqrt(per_core_area) square,
  centered in its grid cell — the spacing factor only widens the pitch
  (blank silicon between cores, no flp blocks there);
- each core is split into three vertical stripes proportional to block
  content area: PArray (P arrays + P vector), SP (P+D scratchpads),
  DEng (D trees + D vector + control).

Power attribution (sustained average = energy / first-order makespan):
- P MAC + vector -> PArray stripes (uniform over the 16 cores);
- SRAM -> SP stripes; D MAC -> DEng stripes;
- NoC bytes * 8 pJ/B -> split between the NoC and MC_PCIe bands
  proportional to their areas (assumption, documented);
- DRAM energy -> the 4 DRAM dies, evenly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from tvsim_core.energy.thermal import ThermalRCConfig

from third_party.hotspot.generate_configs import (
    GRID_COLS,
    GRID_ROWS,
    PACKAGE_PLATE_K,
    PACKAGE_PLATE_SPECIFIC_HEAT,
    PACKAGE_PLATE_THICKNESS_M,
    SI_SPECIFIC_HEAT,
    SINK_OVERHANG_M,
    SPREADER_OVERHANG_M,
    TIM_SPECIFIC_HEAT,
    hb_resistivity,
    render_flp_single_block,
    render_lcf,
)

# die-level fixed area decomposition (mm^2), parameter-table frozen values
MC_PCIE_AREA_MM2 = 40.0 + 8.34
NOC_AREA_MM2 = 12.7 + 1.19  # NoC + HB pads
DIE_FIXED_MM2 = 62.23
NOC_PJ_PER_BYTE = 8.0  # hardware JSON energy section (Horowitz rule)

# Tasa (ICCAD'25) Table II heat-sink boundary for the "air" cooling tier:
# lumped convection resistance 0.1 K/W at the Tasa stack footprint (480 mm^2,
# the same value ThermalRCConfig.stack_area_mm2 carries), scaled by inverse area.
TASA_SINK_R_KW = 0.1
TASA_SINK_REF_AREA_MM2 = 480.0
# Jetson AGX Orin TDG-10943-001 v1.1 worked example: balanced 50 W,
# ambient 50 C, theta_pa=0.58 K/W (theta_jp=0.36 K/W is separate).
JETSON_AIR_AMBIENT_C = 50.0
JETSON_AIR_SINK_R_KW = 0.58
# RTX 5090 FE specification-derived boundary, not a measured cooler value:
# 575 W, 90 C maximum GPU temperature, assumed 25 C ambient.
RTX5090_AIR_AMBIENT_C = 25.0
RTX5090_AIR_SINK_R_KW = (90.0 - 25.0) / 575.0

# per-core fixed block areas (mm^2)
P_VECTOR_AREA = 0.356 + 1.069 + 0.021
D_VECTOR_AREA = 0.089
CONTROL_AREA = 1.324


def core_block_areas_mm2(p_sp_mib: float, p_arrays: int, d_sp_kib: int,
                         d_trees: int, shared_sram_kib: int = 0,
                         latest_area: bool = False, p_sram_evidence=None) -> dict[str, float]:
    """Per-core content area split into the three floorplan stripes."""
    if latest_area:
        from tvsim_core.area.pd_latest import core_area_breakdown_mm2
        core = core_area_breakdown_mm2(
            p_sp_mib, p_arrays, d_sp_kib, d_trees, p_sram_evidence=p_sram_evidence,
        )
        return {
            "PArray": core["p_sa"] + core["p_vector"] + core["p_sfu"] + core["p_regfile"],
            "SP": core["p_sram_including_shared192"] + core["d_sram_provisional"],
            "DEng": (core["d_trees"] + core["d_vector"] + core["d_sfu"]
                     + core["d_regfile"] + core["control"]),
        }
    return {
        "PArray": 1.078 * p_arrays + P_VECTOR_AREA,
        "SP": (2.368 * p_sp_mib + 0.253 * (d_sp_kib / 128)
               + 0.253 * (shared_sram_kib / 128)),
        "DEng": 0.00675 * d_trees + D_VECTOR_AREA + CONTROL_AREA,
    }


def per_core_area_mm2(p_sp_mib: float, p_arrays: int, d_sp_kib: int,
                      d_trees: int, shared_sram_kib: int = 0,
                      latest_area: bool = False, p_sram_evidence=None) -> float:
    return sum(core_block_areas_mm2(
        p_sp_mib, p_arrays, d_sp_kib, d_trees, shared_sram_kib, latest_area, p_sram_evidence
    ).values())


def logic_floorplan_blocks(p_sp_mib: float, p_arrays: int, d_sp_kib: int,
                           d_trees: int, spacing_f: float,
                           extra_fixed_area_mm2: float = 0.0,
                           shared_sram_kib: int = 0, cores: int = 16,
                           latest_area: bool = False, p_sram_evidence=None
                           ) -> tuple[float, list[tuple[str, float, float, float, float]]]:
    """Return (outline side [m], blocks as (name, w, h, x, y) in meters).

    The default preserves the legacy 16-core model. The latest-area mode uses
    the ASAP7/CACTI core ledger and supports a 4x4 or 4x8 core grid. Extra fixed
    area, including the implementation margin, is assigned to the bottom band.
    """
    if cores % 4:
        raise ValueError("the HotSpot core grid requires a multiple of four")
    core_area = per_core_area_mm2(
        p_sp_mib, p_arrays, d_sp_kib, d_trees, shared_sram_kib, latest_area, p_sram_evidence
    )
    noc_band_area = NOC_AREA_MM2 * cores / 16
    content = (cores * core_area + MC_PCIE_AREA_MM2 + noc_band_area
               + extra_fixed_area_mm2)
    outline = content * spacing_f * spacing_f
    side_mm = math.sqrt(outline)
    side = side_mm * 1e-3

    blocks: list[tuple[str, float, float, float, float]] = []
    mc_h = (MC_PCIE_AREA_MM2 + extra_fixed_area_mm2) / side_mm * 1e-3
    noc_h = noc_band_area / side_mm * 1e-3
    blocks.append(("MC_PCIe", side, mc_h, 0.0, 0.0))
    blocks.append(("NoC", side, noc_h, 0.0, side - noc_h))

    mid_h = side - mc_h - noc_h
    cols = cores // 4
    cell_w = side / cols
    cell_h = mid_h / 4
    ar = cell_w / cell_h
    core_w = math.sqrt(core_area * 1e-6 * ar)
    core_h = core_area * 1e-6 / core_w
    assert core_w <= cell_w * 1.0001 and core_h <= cell_h * 1.0001
    areas = core_block_areas_mm2(
        p_sp_mib, p_arrays, d_sp_kib, d_trees, shared_sram_kib, latest_area, p_sram_evidence
    )
    for r in range(4):
        for q in range(cols):
            cx = q * cell_w + (cell_w - core_w) / 2
            cy = mc_h + r * cell_h + (cell_h - core_h) / 2
            x = cx
            for name in ("PArray", "SP", "DEng"):
                w = areas[name] / core_area * core_w
                blocks.append((f"Core{r}{q}_{name}", w, core_h, x, cy))
                x += w
    return side, blocks


def render_logic_flp(p_sp_mib: float, p_arrays: int, d_sp_kib: int,
                     d_trees: int, spacing_f: float,
                     extra_fixed_area_mm2: float = 0.0,
                     shared_sram_kib: int = 0, cores: int = 16,
                     latest_area: bool = False, p_sram_evidence=None) -> str:
    _, blocks = logic_floorplan_blocks(
        p_sp_mib, p_arrays, d_sp_kib, d_trees, spacing_f, extra_fixed_area_mm2,
        shared_sram_kib, cores, latest_area, p_sram_evidence,
    )
    return "".join(f"{n}\t{w:.9e}\t{h:.9e}\t{x:.9e}\t{y:.9e}\n"
                   for n, w, h, x, y in blocks)


def logic_block_names(cores: int = 16) -> list[str]:
    names = ["MC_PCIe", "NoC"]
    for r in range(4):
        for q in range(cores // 4):
            for sub in ("PArray", "SP", "DEng"):
                names.append(f"Core{r}{q}_{sub}")
    return names


def stack_block_names_dse(thermal: ThermalRCConfig, cores: int = 16) -> list[str]:
    names = [f"DRAM_die{die}" for die in reversed(range(thermal.num_dram_dies))]
    names.extend(logic_block_names(cores))
    return names


def render_hotspot_config_dse(thermal: ThermalRCConfig, outline_side_m: float,
                              cooling: str = "coldplate") -> str:
    """hotspot.config with the convection resistor tied to the outline area.

    cooling="coldplate": r_convec = 1/(HTC*A) (P7' bridge caliber, HTC=10000).
    cooling="air": Tasa (ICCAD'25) Table II heat-sink caliber, 0.1 K/W at the
    Tasa stack footprint (480 mm^2 = ThermalRCConfig.stack_area_mm2), scaled
    by inverse area: r = 0.1 * 480 / outline_mm2.  Ambient identical (318.15 K).
    cooling="jetson_air": Jetson AGX Orin TDG worked-example sink, 0.58 K/W,
    ambient 50 C. cooling="rtx5090_air": specification-derived 65/575 K/W,
    assumed ambient 25 C; this is not a measured FE cooler resistance.
    """
    side = outline_side_m
    area_m2 = side * side
    ambient_c = thermal.coolant_temp_c
    if cooling == "coldplate":
        r_convec = 1.0 / (thermal.htc_w_per_m2k * area_m2)
    elif cooling == "air":
        r_convec = TASA_SINK_R_KW * (TASA_SINK_REF_AREA_MM2 * 1e-6) / area_m2
    elif cooling == "jetson_air":
        r_convec = JETSON_AIR_SINK_R_KW
        ambient_c = JETSON_AIR_AMBIENT_C
    elif cooling == "rtx5090_air":
        r_convec = RTX5090_AIR_SINK_R_KW
        ambient_c = RTX5090_AIR_AMBIENT_C
    else:
        raise ValueError(f"unknown cooling tier: {cooling}")
    ambient_k = ambient_c + 273.15
    return f"""\
# HotSpot 7.0 config for the DSE-81 thermal screen (2026-10-22 flow).
# Cooling tier = {cooling}; ambient = {ambient_c:.2f} C;
# effective sink/convection resistance = {r_convec:.8f} K/W.

-t_chip\t\t\t{thermal.logic_si_thickness_um * 1e-6:.6e}
-k_chip\t\t\t{thermal.logic_si_k_w_per_mk:.1f}
-p_chip\t\t\t{SI_SPECIFIC_HEAT:.4e}
-thermal_threshold\t\t{ambient_k + 40.0:.2f}

-c_convec\t\t\t140.4
-r_convec\t\t\t{r_convec:.8f}
-s_sink\t\t\t{side + SINK_OVERHANG_M:.9e}
-t_sink\t\t\t{PACKAGE_PLATE_THICKNESS_M:.6e}
-k_sink\t\t\t{PACKAGE_PLATE_K:.1f}
-p_sink\t\t\t{PACKAGE_PLATE_SPECIFIC_HEAT:.4e}

-s_spreader\t\t\t{side + SPREADER_OVERHANG_M:.9e}
-t_spreader\t\t\t{PACKAGE_PLATE_THICKNESS_M:.6e}
-k_spreader\t\t\t{PACKAGE_PLATE_K:.1f}
-p_spreader\t\t\t{PACKAGE_PLATE_SPECIFIC_HEAT:.4e}

-t_interface\t\t{thermal.tim_thickness_um * 1e-6:.6e}
-k_interface\t\t{thermal.tim_k_w_per_mk:.1f}
-p_interface\t\t{TIM_SPECIFIC_HEAT:.4e}

-model_secondary\t\t0
-ambient\t\t\t{ambient_k:.2f}
-init_file\t\t\t(null)
-init_temp\t\t\t{ambient_k:.2f}
-steady_file\t\t(null)
-sampling_intvl\t\t3.333e-06
-base_proc_freq\t\t3e+09
-dtm_used\t\t\t0
-model_type\t\t\tgrid
-leakage_used\t\t0
-leakage_mode\t\t0
-package_model_used\t0
-package_config_file\tpackage.config

-block_omit_lateral\t0
-grid_rows\t\t\t{GRID_ROWS}
-grid_cols\t\t\t{GRID_COLS}
-grid_layer_file\t\t(null)
-grid_steady_file\t\t(null)
-grid_map_mode\t\t\tavg
-detailed_3D\t\t\toff
"""


def write_point_configs(out_dir: Path, p_sp_mib: float, p_arrays: int,
                        d_sp_kib: int, d_trees: int, spacing_f: float,
                        thermal: ThermalRCConfig,
                        cooling: str = "coldplate",
                        extra_fixed_area_mm2: float = 0.0,
                        shared_sram_kib: int = 0, cores: int = 16,
                        latest_area: bool = False, p_sram_evidence=None) -> dict[str, Path]:
    """Write the full HotSpot input set for one (config, f) point."""
    out_dir.mkdir(parents=True, exist_ok=True)
    side, _ = logic_floorplan_blocks(
        p_sp_mib, p_arrays, d_sp_kib, d_trees, spacing_f, extra_fixed_area_mm2,
        shared_sram_kib, cores, latest_area, p_sram_evidence,
    )
    files = {
        "stack.lcf": render_lcf(thermal),
        "hotspot.config": render_hotspot_config_dse(thermal, side, cooling),
        "logic.flp": render_logic_flp(
            p_sp_mib, p_arrays, d_sp_kib, d_trees, spacing_f,
            extra_fixed_area_mm2, shared_sram_kib, cores, latest_area, p_sram_evidence,
        ),
    }
    for die in range(thermal.num_dram_dies):
        files[f"dram_die{die}.flp"] = render_flp_single_block(f"DRAM_die{die}", side)
        files[f"hb_{die}.flp"] = render_flp_single_block(f"HB_{die}", side)
    paths = {}
    for name, text in files.items():
        p = out_dir / name
        p.write_text(text, encoding="utf-8")
        paths[name] = p
    return paths


def block_powers_w(energy: dict[str, float], makespan_s: float,
                   noc_bytes: float, thermal: ThermalRCConfig,
                   extra_fixed_area_mm2: float = 0.0, cores: int = 16) -> dict[str, float]:
    """Map the energy ledger onto a 16- or 32-core floorplan.

    NoC energy is split between the NoC and MC/PCIe bands using their areas.
    """
    t = makespan_s
    per_core_array = (energy["e_mac_p_j"] + energy["e_vector_j"]) / t / cores
    per_core_sp = energy["e_sram_j"] / t / cores
    per_core_d = (energy["e_mac_d_j"] + energy.get("e_vector_d_j", 0.0)) / t / cores
    e_noc = noc_bytes * NOC_PJ_PER_BYTE / 1e12
    noc_area = NOC_AREA_MM2 * cores / 16
    noc_share = noc_area / (noc_area + MC_PCIE_AREA_MM2 + extra_fixed_area_mm2)
    powers: dict[str, float] = {}
    for die in range(thermal.num_dram_dies):
        powers[f"DRAM_die{die}"] = energy["e_dram_j"] / t / thermal.num_dram_dies
    powers["NoC"] = e_noc / t * noc_share
    powers["MC_PCIe"] = e_noc / t * (1.0 - noc_share)
    for r in range(4):
        for q in range(cores // 4):
            powers[f"Core{r}{q}_PArray"] = per_core_array
            powers[f"Core{r}{q}_SP"] = per_core_sp
            powers[f"Core{r}{q}_DEng"] = per_core_d
    return powers


def render_ptrace_dse(thermal: ThermalRCConfig, powers_w: dict[str, float],
                      cores: int = 16) -> str:
    names = stack_block_names_dse(thermal, cores)
    missing = [n for n in names if n not in powers_w]
    if missing:
        raise ValueError(f"missing power entries for blocks: {missing}")
    return "\t".join(names) + "\n" + \
        "\t".join(f"{powers_w[n]:.9e}" for n in names) + "\n"
