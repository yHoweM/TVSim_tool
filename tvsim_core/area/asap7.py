"""ASAP7 standard-cell synthesis support for arithmetic-area calibration.

This backend uses the ASAP7 Liberty views with a project-local Yosys binary.
It reports post-synthesis standard-cell area only; it is not a place-and-route,
SRAM-compiler, or foundry-signoff flow.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASAP7_ROOT = ROOT / "third_party" / "asap7"
DEFAULT_YOSYS = ROOT / ".tools" / "yosys" / "bin" / "yosys"


@dataclass(frozen=True)
class ASAP7Config:
    """ASAP7 library selection; TT/0.70 V is the typical-corner default."""

    root: Path = DEFAULT_ASAP7_ROOT
    corner: str = "TT"
    vt: str = "RVT"

    def __post_init__(self) -> None:
        if self.corner not in {"TT", "FF", "SS"}:
            raise ValueError("ASAP7 corner must be TT, FF, or SS")
        if self.vt != "RVT":
            raise ValueError("the integrated flow currently supports the RVT library")

    @property
    def vt_tag(self) -> str:
        return "R"

    @property
    def voltage_v(self) -> float:
        return {"TT": 0.70, "FF": 0.77, "SS": 0.63}[self.corner]

    @property
    def pdk_dir(self) -> Path:
        return self.root / "pdk"

    @property
    def cell_dir(self) -> Path:
        return self.root / "sc7p5t_28"

    @property
    def device_model(self) -> Path:
        return self.pdk_dir / "models" / "hspice" / f"7nm_{self.corner}.pm"

    def liberty_files(self) -> tuple[Path, ...]:
        base = self.cell_dir / "LIB" / "NLDM"
        corner = self.corner
        names = (
            f"asap7sc7p5t_AO_{self.vt}_{corner}_nldm_211120.lib.7z",
            f"asap7sc7p5t_INVBUF_{self.vt}_{corner}_nldm_220122.lib.7z",
            f"asap7sc7p5t_OA_{self.vt}_{corner}_nldm_211120.lib.7z",
            f"asap7sc7p5t_SIMPLE_{self.vt}_{corner}_nldm_211120.lib.7z",
            f"asap7sc7p5t_SEQ_{self.vt}_{corner}_nldm_220123.lib.7z",
        )
        return tuple(base / name for name in names)

    def validate(self) -> None:
        required = [self.device_model, *self.liberty_files()]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("missing ASAP7 inputs:\n  " + "\n  ".join(missing))


def _read_text(path: Path) -> str:
    if path.suffix == ".7z":
        proc = subprocess.run(
            ["7z", "x", "-so", str(path)], capture_output=True, check=False, timeout=120
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode(errors="replace"))
        return proc.stdout.decode("utf-8")
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.read()
    return path.read_text(encoding="utf-8")


def _library_body(text: str) -> tuple[int, int]:
    """Return the outer Liberty library body's open/close brace offsets."""
    match = re.search(r"\blibrary\s*\([^)]*\)\s*\{", text)
    if match is None:
        raise ValueError("no top-level Liberty library statement")
    opening = text.find("{", match.start())
    depth = 0
    index = opening
    in_string = False
    escaped = False
    line_comment = False
    block_comment = False
    while index < len(text):
        char = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        if line_comment:
            if char == "\n":
                line_comment = False
        elif block_comment:
            if char == "*" and following == "/":
                block_comment = False
                index += 1
        elif in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == "/" and following == "/":
            line_comment = True
            index += 1
        elif char == "/" and following == "*":
            block_comment = True
            index += 1
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return opening, index
        index += 1
    raise ValueError("unterminated Liberty library statement")


def merge_liberty_texts(texts: Sequence[str]) -> str:
    """Merge same-technology Liberty cell groups into one ABC-readable file."""
    if not texts:
        raise ValueError("at least one Liberty input is required")
    bodies = [_library_body(text) for text in texts]
    first = texts[0]
    first_open, first_close = bodies[0]
    pieces = [first[:first_close]]
    for text, (opening, closing) in zip(texts[1:], bodies[1:]):
        pieces.append("\n/* merged ASAP7 cell group */\n")
        pieces.append(text[opening + 1:closing])
    pieces.append("\n}\n")
    assert first_open < first_close
    return "".join(pieces)


def prepare_merged_liberty(config: ASAP7Config, workdir: Path) -> Path:
    config.validate()
    texts = [_read_text(path) for path in config.liberty_files()]
    output = workdir / f"asap7_{config.vt_tag}_{config.corner}_nldm.lib"
    output.write_text(merge_liberty_texts(texts), encoding="utf-8")
    return output


def _quote(path: Path) -> str:
    return json.dumps(str(path.resolve()))


def render_yosys_script(
    rtl_files: Sequence[Path], top: str, liberty: Path, workdir: Path,
    abc_script: Path | None = None, abc_delay_ps: float | None = None,
    flatten: bool = True,
) -> str:
    if not rtl_files:
        raise ValueError("at least one RTL input is required")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", top):
        raise ValueError(f"invalid Verilog top-module name: {top}")
    commands = [f"read_liberty -lib {_quote(liberty)}"]
    commands.extend(
        f"read_verilog -sv -I {_quote(path.resolve().parent)} {_quote(path)}"
        for path in rtl_files
    )
    abc_options = ""
    if abc_script is not None:
        abc_options += f" -script {_quote(abc_script)}"
    if abc_delay_ps is not None:
        abc_options += f" -D {abc_delay_ps:g}"
    commands.extend(
        [
            f"hierarchy -check -top {top}",
            f"synth -top {top}{' -flatten' if flatten else ''} -noabc",
            "setundef -zero",
            f"dfflibmap -liberty {_quote(liberty)}",
            f"abc -liberty {_quote(liberty)} -constr {_quote(workdir / 'abc.constr')}{abc_options}",
            f"hilomap -singleton -hicell TIEHIx1_ASAP7_75t_R H "
            f"-locell TIELOx1_ASAP7_75t_R L",
            "opt_clean -purge",
            "check -assert -mapped",
            f"tee -o {_quote(workdir / 'stat.rpt')} stat -liberty {_quote(liberty)}",
            f"write_verilog -nohex -nodec {_quote(workdir / 'netlist.v')}",
            f"write_json {_quote(workdir / 'netlist.json')}",
        ]
    )
    return "\n".join(commands) + "\n"


def parse_stat_report(text: str) -> tuple[int, float]:
    cells = re.findall(r"Number of cells:\s*(\d+)", text)
    if not cells:
        # Yosys 0.69's area-enabled table uses "77    7.377 cells".
        cells = re.findall(r"^\s*(\d+)\s+[\d.eE+-]+\s+cells\s*$", text, flags=re.M)
    areas = re.findall(r"Chip area for (?:top )?module[^\n:]*:\s*([\d.eE+-]+)", text)
    if not cells or not areas:
        raise ValueError("Yosys stat report lacks cell count or chip area")
    return int(cells[-1]), float(areas[-1])


def _git_commit(path: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False, timeout=30,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def run_asap7_synthesis(
    rtl_files: Sequence[Path],
    top: str,
    workdir: Path,
    config: ASAP7Config = ASAP7Config(),
    yosys: Path = DEFAULT_YOSYS,
    timeout_s: int = 1800,
    abc_script: Path | None = None,
    abc_delay_ps: float | None = None,
    flatten: bool = True,
) -> dict:
    """Synthesize one design and return an auditable area result."""
    if not yosys.is_file():
        raise FileNotFoundError(f"project-local Yosys not found: {yosys}")
    if abc_delay_ps is not None and abc_delay_ps <= 0:
        raise ValueError("ABC target delay must be positive")
    workdir.mkdir(parents=True, exist_ok=True)
    liberty = prepare_merged_liberty(config, workdir)
    (workdir / "abc.constr").write_text(
        "set_driving_cell BUFx2_ASAP7_75t_R\nset_load 3.898\n", encoding="utf-8"
    )
    script = render_yosys_script(
        rtl_files, top, liberty, workdir,
        abc_script=abc_script, abc_delay_ps=abc_delay_ps, flatten=flatten,
    )
    script_path = workdir / "synth.ys"
    script_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [str(yosys), "-Q", "-s", str(script_path)],
        cwd=workdir, capture_output=True, text=True, check=False, timeout=timeout_s,
    )
    log_path = workdir / "yosys.log"
    log_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"ASAP7 synthesis failed for {top}; see {log_path}")
    cells, area_um2 = parse_stat_report((workdir / "stat.rpt").read_text(encoding="utf-8"))
    version = subprocess.run(
        [str(yosys), "-V"], capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip()
    result = {
        "schema": "tvsim.asap7.synthesis_area.v1",
        "top": top,
        "rtl_files": [str(path.resolve()) for path in rtl_files],
        "corner": config.corner,
        "vt": config.vt,
        "voltage_v": config.voltage_v,
        "device_model": str(config.device_model.resolve()),
        "pdk_commit": _git_commit(config.pdk_dir),
        "cell_library_commit": _git_commit(config.cell_dir),
        "yosys_version": version,
        "abc_mapping": {
            "script": str(abc_script.resolve()) if abc_script is not None else "Yosys default",
            "target_delay_ps": abc_delay_ps,
            "flattened": flatten,
        },
        "cell_count": cells,
        "area_um2": area_um2,
        "area_mm2": area_um2 * 1e-6,
        "scope": "post-synthesis standard-cell area from ASAP7 NLDM Liberty views",
        "timing_status": "not_evaluated; Yosys stat supplies area, not timing closure",
        "exclusions": [
            "placement, routing, congestion, clock tree and top-level interconnect",
            "FP8/BF16 numerical correctness unless separately proven for the input RTL",
            "foundry SRAM macros and foundry signoff",
        ],
        "artifacts": {
            "log": log_path.name,
            "report": "stat.rpt",
            "netlist": "netlist.v",
            "netlist_json": "netlist.json",
        },
    }
    (workdir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
