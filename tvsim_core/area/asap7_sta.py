"""Post-synthesis static timing analysis for ASAP7 mapped arithmetic units."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPENSTA = ROOT / "third_party" / "opensta" / "build" / "sta"


def _tcl_path(path: Path) -> str:
    return "{" + str(path.resolve()) + "}"


def render_sta_script(
    top: str,
    liberty: Path,
    netlist: Path,
    workdir: Path,
    registered: bool,
    clock_period_ns: float = 2.0,
    data_ports: Sequence[str] | None = None,
) -> str:
    """Render a wireload-free post-synthesis STA script."""
    if clock_period_ns <= 0:
        raise ValueError("clock period must be positive")
    clock_name = "clk" if registered else "vclk"
    clock_port = " [get_ports clk]" if registered else ""
    all_inputs = "[all_inputs]"
    if registered:
        ports = ("a", "b") if data_ports is None else tuple(data_ports)
        all_inputs = "[get_ports {" + " ".join(ports) + "}]"
    # ASAP7's Liberty time unit is 1 ps; convert the user-facing ns period.
    period_ps = clock_period_ns * 1000.0
    return f"""read_liberty {_tcl_path(liberty)}
read_verilog {_tcl_path(netlist)}
link_design {top}
create_clock -name {clock_name} -period {period_ps:.6f}{clock_port}
set_input_delay 0.0 -clock {clock_name} {all_inputs}
set_output_delay 0.0 -clock {clock_name} [all_outputs]
set_driving_cell -lib_cell BUFx2_ASAP7_75t_R {all_inputs}
set_load 3.898 [all_outputs]
check_setup
report_checks -path_delay max -format full -group_path_count 1 -endpoint_path_count 1 -digits 6 > {_tcl_path(workdir / 'checks.rpt')}
report_wns -digits 6 > {_tcl_path(workdir / 'wns.rpt')}
report_tns -digits 6 > {_tcl_path(workdir / 'tns.rpt')}
"""


def _metric(text: str, name: str) -> float:
    match = re.search(rf"\b{name}\s+(?:(?:max|min)\s+)?(-?[\d.eE+]+)", text, flags=re.I)
    if match is None:
        raise ValueError(f"OpenSTA report lacks {name}: {text!r}")
    return float(match.group(1))


def run_asap7_sta(
    top: str,
    workdir: Path,
    registered: bool,
    clock_period_ns: float = 2.0,
    opensta: Path = DEFAULT_OPENSTA,
    data_ports: Sequence[str] | None = None,
) -> dict:
    """Run STA on an existing ASAP7 synthesis workdir."""
    if not opensta.is_file():
        raise FileNotFoundError(f"project-local OpenSTA not found: {opensta}")
    liberty = workdir / "asap7_R_TT_nldm.lib"
    netlist = workdir / "netlist.v"
    for path in (liberty, netlist):
        if not path.is_file():
            raise FileNotFoundError(f"missing synthesis artifact: {path}")
    script = render_sta_script(
        top, liberty, netlist, workdir, registered, clock_period_ns, data_ports
    )
    script_path = workdir / "sta.tcl"
    script_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [str(opensta), "-exit", "-threads", "2", str(script_path.resolve())],
        cwd=workdir, capture_output=True, text=True, check=False, timeout=300,
    )
    log_path = workdir / "opensta.log"
    log_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"ASAP7 STA failed for {top}; see {log_path}")
    wns_ps = _metric((workdir / "wns.rpt").read_text(), "wns")
    tns_ps = _metric((workdir / "tns.rpt").read_text(), "tns")
    checks_text = (workdir / "checks.rpt").read_text()
    slack_matches = re.findall(r"(-?[\d.eE+]+)\s+slack \((?:MET|VIOLATED)\)", checks_text)
    if not slack_matches:
        raise ValueError("OpenSTA checks report lacks path slack")
    worst_slack_ps = float(slack_matches[-1])
    startpoint = re.search(r"Startpoint:\s*(.+)", checks_text)
    endpoint = re.search(r"Endpoint:\s*(.+)", checks_text)
    wns = wns_ps / 1000.0
    tns = tns_ps / 1000.0
    version = subprocess.run(
        [str(opensta), "-version"], capture_output=True, text=True, check=False, timeout=30,
    )
    result = {
        "schema": "tvsim.asap7.post_synthesis_sta.v1",
        "top": top,
        "clock_period_ns": clock_period_ns,
        "frequency_mhz": 1000.0 / clock_period_ns,
        "corner": "TT",
        "vt": "RVT",
        "wns_ns": wns,
        "tns_ns": tns,
        "worst_slack_ns": worst_slack_ps / 1000.0,
        "critical_path": {
            "startpoint": startpoint.group(1).strip() if startpoint else None,
            "endpoint": endpoint.group(1).strip() if endpoint else None,
        },
        "timing_pass": worst_slack_ps >= 0.0,
        "opensta_version": (version.stdout + version.stderr).strip(),
        "scope": "post-synthesis STA with Liberty timing and ideal wires",
        "constraints": {
            "input_delay_ns": 0.0,
            "output_delay_ns": 0.0,
            "driving_cell": "BUFx2_ASAP7_75t_R",
            "output_load_ff": 3.898,
        },
        "exclusions": [
            "placement and routing parasitics",
            "clock-tree insertion, jitter, skew and uncertainty",
            "on-chip variation and foundry timing signoff",
        ],
        "artifacts": {"script": script_path.name, "checks": "checks.rpt", "log": log_path.name},
    }
    (workdir / "sta_result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
