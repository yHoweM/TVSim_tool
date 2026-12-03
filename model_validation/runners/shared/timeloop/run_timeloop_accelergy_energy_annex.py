#!/usr/bin/env python3
"""Accelergy energy annex for the TVSim x Timeloop GEMM cross-check.

Re-prices three representative cross-check shapes through Accelergy 0.4 and
compares the per-action energy ledger with TVSim's energy coefficient chain
(tvsim_core/inputs/hardware_config/modeled_asic_3d.json). Both sides consume the
SAME Timeloop action counts (timeloop-model stats of the pinned OS mapping),
so the annex validates the accounting chain end-to-end; coefficient
provenance per row (see process/tvsim2_qwen35/notes/p32_timeloop_crosscheck.md):

  MACC int8        0.077 pJ/MAC on BOTH sides (TVSim literature coefficient;
                   the annex checks accounting, not this coefficient)
  GlobalBuffer     CACTI 7.0 + TVSim 7nm extension, 1.2 MB subbank macro:
                   35.4876/41.0378 pJ per 64B access (independent CACTI run,
                   model_validation/cacti_calibration) vs TVSim's rounded
                   0.554/0.641 pJ/B coefficients sourced from the same CACTI
  RegisterFile     CACTI 7nm rf_8KB proxy (0.0289/0.0405 pJ/B) vs TVSim's
                   standard-cell vector-RF coefficients (0.02/0.025 pJ/B);
                   genuinely different provenance, expect RF-row delta
  DRAM             LPDDR5 21.7/22.0 pJ/B on BOTH sides (same Samsung source)

Run after run_timeloop_gemm_crosscheck.py (needs its timeloop stats).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_timeloop_gemm_crosscheck import RUN_DIR, TEMPLATE_DIR, _parse_stats

ACCELERGY = "/home/yunhao.ma/.conda/envs/turbodiffusion/bin/accelergy"
ANNEX_RUN_DIR = ROOT / "third_party" / "timeloop" / "runs" / "energy_annex"
EVIDENCE_DIR = ROOT / "model_validation" / "evidence" / "shared" / "timeloop"
HARDWARE_JSON = ROOT / "tvsim_core" / "inputs" / "hardware_config" / "modeled_asic_3d.json"

ANNEX_SHAPES = (
    {"model": "wan21_1_3b", "op": "qkv_out_proj", "m": 256, "n": 1536, "k": 1536},
    {"model": "wan21_1_3b", "op": "ffn_up", "m": 256, "n": 8960, "k": 1536},
    {"model": "wan21_1_3b", "op": "self_qk", "m": 256, "n": 256, "k": 128},
)

ARCH_YAML = """architecture:
  version: 0.3
  subtree:
  - name: xcheck
    attributes:
      technology: "7nm"
      latency: "1ns"
    local:
    - name: GlobalBuffer
      class: SRAM
      attributes:
        width: 512
        depth: 19200
        n_rd_ports: 0
        n_wr_ports: 0
        n_rdwr_ports: 2
        n_banks: 1
    - name: RF
      class: regfile
      attributes:
        width: 8
        depth: 4
    - name: MACC
      class: intmac
      attributes:
        datawidth: 8
        num_pipeline_stages: 1
"""


def action_counts_from_stats(shape: dict) -> dict:
    name = f"{shape['model']}_{shape['op']}_m{shape['m']}_n{shape['n']}_k{shape['k']}"
    stats = _parse_stats((RUN_DIR / name / "timeloop-model.stats.txt").read_text())
    gb = stats["levels"]["GlobalBuffer"]
    mm = stats["levels"]["MainMemory"]
    rf = stats["levels"]["RegisterFile"]["C"]
    rf_instances = rf["utilized_instances"]
    counts = {
        "macs": shape["m"] * shape["n"] * shape["k"],
        "gb_read_bytes": gb["A"]["reads"] + gb["B"]["reads"],
        "gb_write_bytes": gb["A"]["fills"] + gb["B"]["fills"] + gb["C"]["updates"],
        "rf_read_bytes": rf["reads"] * rf_instances,
        "rf_write_bytes": rf["updates"] * rf_instances,
        "dram_read_bytes": sum(mm[d]["reads"] for d in mm),
        "dram_write_bytes": sum(mm[d]["updates"] for d in mm),
        "cycles": stats["cycles"],
    }
    if counts["gb_read_bytes"] % 64 or counts["gb_write_bytes"] % 64:
        raise ValueError(f"{name}: SRAM byte counts not 64B-aligned")
    return counts


def run_accelergy_leg(shape: dict, counts: dict, case_dir: Path) -> dict:
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "arch.yaml").write_text(ARCH_YAML)
    actions = {
        "action_counts": {
            "version": 0.2,
            "local": [
                {
                    "name": "xcheck.GlobalBuffer",
                    "action_counts": [
                        {"name": "read",
                         "arguments": {"data_delta": 0, "address_delta": 0},
                         "counts": counts["gb_read_bytes"] // 64},
                        {"name": "write",
                         "arguments": {"data_delta": 0, "address_delta": 0},
                         "counts": counts["gb_write_bytes"] // 64},
                    ],
                },
                {
                    "name": "xcheck.RF",
                    "action_counts": [
                        {"name": "read",
                         "arguments": {"data_delta": 0, "address_delta": 0},
                         "counts": counts["rf_read_bytes"]},
                        {"name": "write",
                         "arguments": {"data_delta": 0, "address_delta": 0},
                         "counts": counts["rf_write_bytes"]},
                    ],
                },
                {
                    "name": "xcheck.MACC",
                    "action_counts": [
                        {"name": "mac_random", "counts": counts["macs"]},
                    ],
                },
            ],
        }
    }
    (case_dir / "action_counts.yaml").write_text(yaml.safe_dump(actions))
    completed = subprocess.run(
        [ACCELERGY, "-o", str(case_dir / "out"),
         str(case_dir / "arch.yaml"), str(case_dir / "action_counts.yaml")],
        capture_output=True, text=True, timeout=600,
    )
    (case_dir / "stdout.log").write_text(completed.stdout + completed.stderr)
    if completed.returncode != 0:
        raise RuntimeError(f"accelergy failed; see {case_dir}/stdout.log")
    estimation = yaml.safe_load((case_dir / "out" / "energy_estimation.yaml").read_text())
    per_component = {
        entry["name"]: float(entry["energy"])
        for entry in estimation["energy_estimation"]["components"]
    }
    return {
        "sram_pj": per_component["xcheck.GlobalBuffer"],
        "rf_pj": per_component["xcheck.RF"],
        "mac_pj": per_component["xcheck.MACC"],
    }


def run_tvsim_leg(counts: dict, energy_coeffs: dict) -> dict:
    mac = counts["macs"] * energy_coeffs["mac_pj_per_op"]["int8"]
    sram = (
        counts["gb_read_bytes"] * energy_coeffs["sram_pj_per_byte"]["global_read"]
        + counts["gb_write_bytes"] * energy_coeffs["sram_pj_per_byte"]["global_write"]
    )
    rf = (
        counts["rf_read_bytes"] * energy_coeffs["vector_rf_pj_per_byte"]["read"]
        + counts["rf_write_bytes"] * energy_coeffs["vector_rf_pj_per_byte"]["write"]
    )
    dram = (
        counts["dram_read_bytes"] * energy_coeffs["memory_pj_per_byte"]["lpddr5_read"]
        + counts["dram_write_bytes"] * energy_coeffs["memory_pj_per_byte"]["lpddr5_write"]
    )
    return {"mac_pj": mac, "sram_pj": sram, "rf_pj": rf, "dram_pj": dram}


def main() -> None:
    energy_coeffs = json.loads(HARDWARE_JSON.read_text())["energy"]
    rows = []
    for shape in ANNEX_SHAPES:
        counts = action_counts_from_stats(shape)
        name = f"{shape['model']}_{shape['op']}_m{shape['m']}_n{shape['n']}_k{shape['k']}"
        accelergy = run_accelergy_leg(shape, counts, ANNEX_RUN_DIR / name)
        tvsim_core = run_tvsim_leg(counts, energy_coeffs)
        # DRAM is priced with the identical LPDDR5 coefficient on both sides.
        dram_pj = (
            counts["dram_read_bytes"] * energy_coeffs["memory_pj_per_byte"]["lpddr5_read"]
            + counts["dram_write_bytes"] * energy_coeffs["memory_pj_per_byte"]["lpddr5_write"]
        )
        accelergy_total = accelergy["mac_pj"] + accelergy["sram_pj"] + accelergy["rf_pj"] + dram_pj
        tvsim_total = sum(tvsim_core.values())
        row = {
            **shape,
            "action_counts": counts,
            "ledger_pj": {
                "mac": {"accelergy": accelergy["mac_pj"], "tvsim_core": tvsim_core["mac_pj"]},
                "sram_global": {"accelergy": accelergy["sram_pj"], "tvsim_core": tvsim_core["sram_pj"]},
                "register_file": {"accelergy": accelergy["rf_pj"], "tvsim_core": tvsim_core["rf_pj"]},
                "dram": {"accelergy": dram_pj, "tvsim_core": tvsim_core["dram_pj"]},
            },
            "total_pj": {"accelergy": accelergy_total, "tvsim_core": tvsim_total},
            "delta_percent": {
                key: (accelergy_val - tvsim_val) / tvsim_val * 100.0
                for (key, accelergy_val), tvsim_val in zip(
                    (("mac", accelergy["mac_pj"]),
                     ("sram_global", accelergy["sram_pj"]),
                     ("register_file", accelergy["rf_pj"]),
                     ("total", accelergy_total)),
                    (tvsim_core["mac_pj"], tvsim_core["sram_pj"], tvsim_core["rf_pj"], tvsim_total),
                )
            },
        }
        rows.append(row)
        print(
            f"{name}: total accelergy={accelergy_total:.4g} pJ tvsim_core={tvsim_total:.4g} pJ "
            f"delta={row['delta_percent']['total']:+.2f}% "
            f"(sram {row['delta_percent']['sram_global']:+.3f}%, "
            f"rf {row['delta_percent']['register_file']:+.1f}%)",
            flush=True,
        )

    result = {
        "evidence_status": "energy_accounting_annex_not_silicon_validation",
        "accelergy_version": "0.4",
        "coefficient_provenance": {
            "mac": "TVSim literature coefficient (Horowitz 2014 + TPUv4i) on BOTH sides; accounting-only check",
            "sram_global": "CACTI 7.0 + TVSim 7nm extension (independent) vs TVSim rounded coefficients from the same CACTI",
            "register_file": "CACTI 7nm rf_8KB proxy vs TVSim standard-cell vector-RF coefficients (different provenance)",
            "dram": "identical LPDDR5 21.7/22.0 pJ/B on both sides",
        },
        "action_count_source": "timeloop-model stats of the pinned 64x64 OS mapping",
        "rows": rows,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    out = EVIDENCE_DIR / "timeloop_accelergy_energy_annex.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
