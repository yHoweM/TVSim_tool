#!/usr/bin/env python3
"""Extract post-synthesis D-tree power, using only leakage for P45 accounting."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from tvsim_core.area.asap7_sta import DEFAULT_OPENSTA

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "model_validation" / "evidence" / "asap7" / "dtree64"


def _tcl_path(path: Path) -> str:
    return "{" + str(path.resolve()) + "}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=OUT)
    parser.add_argument("--opensta", type=Path, default=DEFAULT_OPENSTA)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    liberty = workdir / "asap7_R_TT_nldm.lib"
    netlist = workdir / "netlist.v"
    for path in (liberty, netlist):
        if not path.is_file():
            raise FileNotFoundError(f"missing D-tree synthesis artifact: {path}")
    report = workdir / "power.rpt"
    script = workdir / "power.tcl"
    script.write_text(
        f"""read_liberty {_tcl_path(liberty)}
read_verilog {_tcl_path(netlist)}
link_design bf16_dtree64
create_clock -name clk -period 2000.000000 [get_ports clk]
set_input_delay 0.0 -clock clk [get_ports {{rst_n in_valid a b}}]
set_output_delay 0.0 -clock clk [all_outputs]
set_driving_cell -lib_cell BUFx2_ASAP7_75t_R [get_ports {{rst_n in_valid a b}}]
set_load 3.898 [all_outputs]
report_power -digits 9 > {_tcl_path(report)}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(args.opensta), "-exit", "-threads", "2", str(script)],
        cwd=workdir,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    (workdir / "power_opensta.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError("OpenSTA D-tree power analysis failed")
    groups = {}
    for line in report.read_text(encoding="utf-8").splitlines():
        match = re.match(
            r"^(Sequential|Combinational|Clock|Macro|Pad|Total)\s+"
            r"([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",
            line,
        )
        if match:
            groups[match.group(1).lower()] = {
                "internal_w": float(match.group(2)),
                "switching_w": float(match.group(3)),
                "leakage_w": float(match.group(4)),
                "total_w": float(match.group(5)),
            }
    if "total" not in groups:
        raise ValueError(f"OpenSTA power report has no total row: {report}")
    result = {
        "schema": "tvsim.asap7.dtree64_power.v1",
        "top": "bf16_dtree64",
        "corner": "TT",
        "vt": "RVT",
        "voltage_v": 0.7,
        "clock_period_ns": 2.0,
        "groups": groups,
        "leakage_w_per_tree": groups["total"]["leakage_w"],
        "p45_usage": "Only static leakage is added to Decode energy; dynamic arithmetic is already counted by action coefficients",
        "scope": "post-synthesis OpenSTA power with default activity and ideal wires; no P&R, CTS or signoff",
        "artifacts": {"script": script.name, "report": report.name, "netlist": netlist.name},
    }
    output = workdir / "power_result.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"D-tree leakage = {result['leakage_w_per_tree'] * 1e6:.6f} uW/tree")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
