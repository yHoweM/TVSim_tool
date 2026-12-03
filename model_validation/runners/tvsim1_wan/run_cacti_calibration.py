#!/usr/bin/env python3
"""Run CACTI 7.0 SRAM calibration for TVSim's three-tier memory hierarchy.

Generates cfg files, runs CACTI at 22nm and 7nm (extended), and emits a JSON
table comparing access latency / dynamic energy / leakage / area against TVSim's
configured values.

Usage:
    python run_cacti_calibration.py --cacti-dir /tmp/cacti --workdir /tmp/cacti_run
    # (build CACTI and apply model_validation/cacti_calibration/parameter.cc.7nm.patch first)

Outputs `<workdir>/cacti_calibration.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

# TVSim configured values (from tvsim_core/inputs/hardware_config/modeled_asic_3d.json).
# Latency in ns; energy in pJ/byte for a 64-byte cache line.
TVSIM_REFERENCE = {
    "rf_8KB":       {"latency_ns": 0.250, "energy_pj_per_byte": 0.020},
    "local_128KB":  {"latency_ns": 0.307, "energy_pj_per_byte": 0.251},
    "global_1_2MB":  {"latency_ns": 0.759, "energy_pj_per_byte": 0.554},
}

# (name, size_bytes, banks, tag_size, cache_type, associativity)
CONFIGS = [
    ("rf_8KB",      8192,    1, 0,          "ram",    1),
    ("local_128KB",  131072,  4, '"default"', "cache",  2),
    ("global_1_2MB", 1258292, 1, '"default"', "cache",  2),
]

LINE_BYTES = 64  # CACTI cfg block size


def build_cfg(base_cfg: str, size: int, banks: int, tag: str, ctype: str, assoc: int, tech_nm: float) -> str:
    """Inject target parameters into the CACTI baseline cfg, commenting out defaults."""
    def force_comment(text: str, pattern: str) -> str:
        return re.sub(rf"^(//)?{pattern}", "//", text, flags=re.M)

    t = base_cfg
    for p in [
        r"-size \(bytes\) \d+",
        r"-technology \(u\) 0\.\d+",
        r"-UCA bank count \d+",
        r"-tag size \(b\) " + r'"?[\w"]+?',
        r"-cache type " + r'"?[\w"]+?',
        r"-associativity \d+",
    ]:
        t = force_comment(t, p)
    t += (
        f"\n-size (bytes) {size}\n"
        f"-technology (u) {tech_nm:.3f}\n"
        f"-UCA bank count {banks}\n"
        f"-tag size (b) {tag}\n"
        f'-cache type "{ctype}"\n'
        f"-associativity {assoc}\n"
    )
    return t


def run_one(cacti_bin: Path, cfg_path: Path, out_path: Path) -> dict:
    subprocess.run(
        f"cd {cacti_bin.parent} && {cacti_bin} -infile {cfg_path} > {out_path} 2>&1",
        shell=True, timeout=180, check=True,
    )
    out = out_path.read_text()

    def g(p: str):
        m = re.search(p, out)
        return float(m.group(1)) if m else None

    return {
        "access_ns": g(r"Access time \(ns\):\s+([\d.]+)"),
        "cycle_ns": g(r"Cycle time \(ns\):\s+([\d.]+)"),
        "dyn_read_nJ": g(r"Total dynamic read energy per access \(nJ\):\s+([\d.eE+-]+)"),
        "dyn_write_nJ": g(r"Total dynamic write energy per access \(nJ\):\s+([\d.eE+-]+)"),
        "leakage_mW": g(r"Total leakage power of a bank \(mW\):\s+([\d.eE+-]+)"),
        "area_mm2": g(r"Data array: Area \(mm2\):\s+([\d.eE+-]+)"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cacti-dir", default=Path("/tmp/cacti"), type=Path)
    ap.add_argument("--workdir", default=Path("/tmp/cacti_run"), type=Path)
    ap.add_argument("--out", default=None, type=Path)
    args = ap.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    cacti_bin = args.cacti_dir / "cacti"
    base_cfg = (args.cacti_dir / "cache.cfg").read_text()

    results = []
    for name, size, banks, tag, ctype, assoc in CONFIGS:
        entry = {"name": name, "size_bytes": size, "banks": banks, "cache_type": ctype}
        for tech in (22, 7):
            tech_nm = 0.022 if tech == 22 else 0.007
            cfg_text = build_cfg(base_cfg, size, banks, tag, ctype, assoc, tech_nm)
            cfg_path = args.workdir / f"{name}_{tech}nm.cfg"
            cfg_path.write_text(cfg_text)
            out_path = args.workdir / f"{name}_{tech}nm.out"
            r = run_one(cacti_bin, cfg_path, out_path)
            r["tech_nm"] = tech
            r["dyn_read_pJ_per_byte"] = r["dyn_read_nJ"] * 1e3 / LINE_BYTES if r["dyn_read_nJ"] else None
            r["dyn_write_pJ_per_byte"] = r["dyn_write_nJ"] * 1e3 / LINE_BYTES if r["dyn_write_nJ"] else None
            entry[f"cacti_{tech}nm"] = r
        # TVSim reference + deltas against 7nm
        tv = TVSIM_REFERENCE[name]
        c7 = entry["cacti_7nm"]
        entry["tvsim_core"] = tv
        if c7["access_ns"]:
            entry["delta_latency_pct"] = (tv["latency_ns"] - c7["access_ns"]) / c7["access_ns"] * 100
        if c7["dyn_read_pJ_per_byte"]:
            entry["delta_energy_pct"] = (tv["energy_pj_per_byte"] - c7["dyn_read_pJ_per_byte"]) / c7["dyn_read_pJ_per_byte"] * 100
        results.append(entry)

    out_path = args.out or (args.workdir / "cacti_calibration.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"saved {out_path}")

    # Print summary table
    print(f"\n{'Layer':<16} {'7nm acc(ns)':<11} {'TVSim(ns)':<10} {'Δ lat':<8} {'7nm pJ/B':<9} {'TVSim pJ/B':<11} {'Δ ene'}")
    for r in results:
        c7 = r["cacti_7nm"]
        tv = r["tvsim_core"]
        print(f"{r['name']:<16} {c7['access_ns']:<11.3f} {tv['latency_ns']:<10.3f} {r['delta_latency_pct']:+7.1f}%  {c7['dyn_read_pJ_per_byte']:<9.3f} {tv['energy_pj_per_byte']:<11.3f} {r['delta_energy_pct']:+.1f}%")


if __name__ == "__main__":
    main()
