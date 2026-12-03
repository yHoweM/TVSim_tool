#!/usr/bin/env python3
"""Operator-level TVSim x Timeloop cross-check on Wan GEMM shapes.

Second independent anchor for TVSim's compute envelope (the first is the
SCALE-Sim differential in run_scalesim_os_validation.py). For each GEMM shape
on the grid we compare, on the SAME pinned output-stationary dataflow:

  (a) compute cycles  — TVSim tile envelope (fill + body + drain per output
      tile, tvsim_core/lowering/gemm.py) vs Timeloop's mapped loop-nest cycles
      (temporal trip count; Timeloop does not model systolic fill/drain skew);
  (b) per-buffer access counts — GlobalBuffer A/B element reads and C writes
      (Timeloop multicast-aware) vs TVSim's envelope counting rule (each
      operand element read once per output tile it feeds; C written once).

Shape grid (honest reconstruction — see process/tvsim2_qwen35/notes/p32_timeloop_crosscheck.md):
the JSA-R1 "30 GEMM" Wan grid could not be located as a single artifact, so
the grid is rebuilt from the Wan2.1 IR generator operator shapes
(tvsim_core/ir_generator/wan.py, configs in tvsim_core/inputs/AIworkload_config/) at
four token lengths T in {64, 128, 256, 512} (all multiples of the 64x64 tile
so every shape factorizes exactly), plus the token-independent cross-K/V
projection and three Wan2.1-14B shapes at T=256: 7 shapes x 4 T + 1 + 3 = 32.

PASS criterion (draft, rationale in the process doc): the raw cycle delta is
PASSed if it is structurally explainable — after subtracting the analytically
expected fill/drain offset (R-1 + C-1 = 126 cycles per output tile) the
residual MAPE must be <= 1%; buffer access counts must match exactly.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from tvsim_core.lowering.gemm import lower_output_stationary_gemm

TIMELOOP_DIR = ROOT / "third_party" / "timeloop"
TEMPLATE_DIR = Path(__file__).resolve().parent / "timeloop_xcheck"
RUN_DIR = TIMELOOP_DIR / "runs" / "xcheck"
EVIDENCE_DIR = ROOT / "model_validation" / "evidence" / "shared" / "timeloop"

# timeloopfe shells out to the timeloop-model binary by name.
os.environ["PATH"] = str(TIMELOOP_DIR / "bin") + os.pathsep + os.environ.get("PATH", "")

ARRAY = 64  # 64x64 output-stationary array (JSA modeled-ASIC design point)

# Wan2.1 model dims (tvsim_core/inputs/AIworkload_config/wan21_1_3b_480p.json).
WAN_1_3B = {"hidden": 1536, "ffn": 8960, "head_dim": 128, "text_len": 512, "text_dim": 4096}
WAN_14B = {"hidden": 5120, "ffn": 13824, "head_dim": 128, "text_len": 512, "text_dim": 5120}
TOKEN_GRID = (64, 128, 256, 512)


def build_shape_grid() -> list[dict]:
    """Wan block GEMM operator shapes x token lengths (see module docstring)."""

    shapes: list[dict] = []

    def add(model: str, op: str, m: int, n: int, k: int) -> None:
        shapes.append({"model": model, "op": op, "m": m, "n": n, "k": k})

    cfg = WAN_1_3B
    h, f, hd, l, d = (cfg[k] for k in ("hidden", "ffn", "head_dim", "text_len", "text_dim"))
    for t in TOKEN_GRID:
        add("wan21_1_3b", "qkv_out_proj", t, h, h)
        add("wan21_1_3b", "self_qk", t, t, hd)
        add("wan21_1_3b", "self_pv", t, hd, t)
        add("wan21_1_3b", "cross_qk", t, l, hd)
        add("wan21_1_3b", "cross_pv", t, hd, l)
        add("wan21_1_3b", "ffn_up", t, f, h)
        add("wan21_1_3b", "ffn_down", t, h, f)
    add("wan21_1_3b", "cross_kv_proj", l, h, d)

    cfg = WAN_14B
    h, f = cfg["hidden"], cfg["ffn"]
    t = 256
    add("wan21_14b", "qkv_out_proj", t, h, h)
    add("wan21_14b", "ffn_up", t, f, h)
    add("wan21_14b", "ffn_down", t, h, f)
    return shapes


# ---------------------------------------------------------------------------
# TVSim leg: tile envelope + documented counting rules
# ---------------------------------------------------------------------------


def run_tvsim_leg(shape: dict) -> dict:
    m, n, k = shape["m"], shape["n"], shape["k"]
    tiles = lower_output_stationary_gemm("x", m, n, k, ARRAY, ARRAY, k)
    cycles = sum(tile.total_cycles for tile in tiles)
    mt = math.ceil(m / ARRAY)
    nt = math.ceil(n / ARRAY)
    return {
        "cycles": cycles,
        "m_tiles": mt,
        "n_tiles": nt,
        "fill_drain_cycles": (ARRAY - 1 + ARRAY - 1) * mt * nt,
        "counts": {
            # Each A element is read once per 64-wide N tile it feeds
            # (row-multicast inside a tile); B symmetrically; C written once.
            "buffer_a_reads": m * k * nt,
            "buffer_b_reads": k * n * mt,
            "buffer_c_writes": m * n,
            "macs": m * n * k,
        },
    }


# ---------------------------------------------------------------------------
# Timeloop leg: fully-specified OS mapping via timeloopfe + timeloop-model
# (zero mapping search: a complete mapping is evaluated directly)
# ---------------------------------------------------------------------------


def _render(template: str, **substitutions: int) -> str:
    text = template
    for key, value in substitutions.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def _parse_stats(stats_text: str) -> dict:
    """Parse cycles and per-level per-dataspace accesses from timeloop stats."""

    cycles_match = re.search(r"^\s*Cycles\s*:\s*(\d+)", stats_text, re.MULTILINE)
    if cycles_match is None:
        raise ValueError("no Cycles line in timeloop stats output")
    result: dict = {"cycles": int(cycles_match.group(1)), "levels": {}}

    # Detailed buffer sections look like:
    #   === GlobalBuffer ===
    #     A:
    #       Scalar reads (per-instance)              : 2359296
    #       Scalar fills (per-instance)              : 98304
    #       Scalar updates (per-instance)            : 0
    sections = re.split(r"^===\s*(.+?)\s*===\s*$", stats_text, flags=re.MULTILINE)
    # sections = [pre, name1, body1, name2, body2, ...]
    for name, body in zip(sections[1::2], sections[2::2]):
        level: dict = {}
        for ds_match in re.finditer(
            r"^\s{4}(\w+):\s*\n(.*?)(?=^\s{4}\w+:\s*\n|\Z)",
            body,
            re.MULTILINE | re.DOTALL,
        ):
            ds_name, ds_body = ds_match.group(1), ds_match.group(2)

            def _scalar(metric: str) -> int:
                m = re.search(
                    rf"Scalar {metric} \(per-instance\)\s*:\s*(\d+)", ds_body
                )
                return int(m.group(1)) if m else 0

            reads = _scalar("reads")
            fills = _scalar("fills")
            updates = _scalar("updates")
            instances = re.search(
                r"Utilized instances \(max\)\s*:\s*(\d+)", ds_body
            )
            if reads or fills or updates:
                level[ds_name] = {
                    "reads": reads,
                    "fills": fills,
                    "updates": updates,
                    "utilized_instances": int(instances.group(1)) if instances else 1,
                }
        if level and name not in result["levels"]:
            result["levels"][name] = level
    return result


def run_timeloop_leg(shape: dict, run_root: Path) -> dict:
    from timeloopfe.common.backend_calls import call_model
    from timeloopfe.v4 import Specification

    m, n, k = shape["m"], shape["n"], shape["k"]
    mt = math.ceil(m / ARRAY)
    nt = math.ceil(n / ARRAY)
    name = f"{shape['model']}_{shape['op']}_m{m}_n{n}_k{k}"
    case_dir = run_root / name
    case_dir.mkdir(parents=True, exist_ok=True)

    (case_dir / "arch.yaml").write_text((TEMPLATE_DIR / "arch.yaml").read_text())
    (case_dir / "prob.yaml").write_text(
        _render((TEMPLATE_DIR / "prob.yaml").read_text(), M=m, N=n, K=k)
    )
    (case_dir / "map.yaml").write_text(
        _render((TEMPLATE_DIR / "map.yaml").read_text(), MT=mt, NT=nt, K=k)
    )

    spec = Specification.from_yaml_files(
        str(case_dir / "arch.yaml"),
        str(case_dir / "prob.yaml"),
        str(case_dir / "map.yaml"),
    )
    proc = call_model(spec, output_dir=str(case_dir), return_proc=True)
    if proc.wait() != 0:
        raise RuntimeError(f"timeloop-model failed for {name}; see {case_dir}")
    stats_path = case_dir / "timeloop-model.stats.txt"
    return _parse_stats(stats_path.read_text())


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def compare(shape: dict, tvsim_core: dict, timeloop: dict) -> dict:
    tl_cycles = timeloop["cycles"]
    tv_cycles = tvsim_core["cycles"]
    ape = abs(tv_cycles - tl_cycles) / tl_cycles * 100.0
    offset = tv_cycles - tl_cycles
    expected_offset = tvsim_core["fill_drain_cycles"]
    residual = offset - expected_offset
    residual_ape = abs(residual) / tl_cycles * 100.0

    gb = timeloop["levels"].get("GlobalBuffer", {})
    rf = timeloop["levels"].get("RegisterFile", {})
    tl_a = gb.get("A", {}).get("reads", 0)
    tl_b = gb.get("B", {}).get("reads", 0)
    tl_cw = gb.get("C", {}).get("updates", 0)
    rf_c = rf.get("C", {})
    counts = {
        "a_reads": {"tvsim_core": tvsim_core["counts"]["buffer_a_reads"], "timeloop": tl_a},
        "b_reads": {"tvsim_core": tvsim_core["counts"]["buffer_b_reads"], "timeloop": tl_b},
        "c_writes": {"tvsim_core": tvsim_core["counts"]["buffer_c_writes"], "timeloop": tl_cw},
    }
    counts_match = all(v["tvsim_core"] == v["timeloop"] for v in counts.values())
    macs = tvsim_core["counts"]["macs"]
    return {
        **shape,
        "tvsim_cycles": tv_cycles,
        "timeloop_cycles": tl_cycles,
        "ape_percent": ape,
        "cycle_offset": offset,
        "expected_fill_drain_offset": expected_offset,
        "offset_residual": residual,
        "residual_ape_percent": residual_ape,
        "counts": counts,
        "counts_match": counts_match,
        # Reference-only per-PE psum RF accounting (not part of the PASS gate):
        # reads = (K-1) per output element (first accumulate initializes),
        # updates = K per output element; totals over all 4096 PEs.
        "register_file_c": {
            "timeloop_reads_total": rf_c.get("reads", 0) * rf_c.get("utilized_instances", 1),
            "timeloop_updates_total": rf_c.get("updates", 0) * rf_c.get("utilized_instances", 1),
            "expected_reads": macs - shape["m"] * shape["n"],
            "expected_updates": macs,
        },
        "timeloop_levels": timeloop["levels"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--only", type=str, default=None, help="substring filter")
    parser.add_argument("--output", type=Path, default=EVIDENCE_DIR / "timeloop_gemm_crosscheck.json")
    args = parser.parse_args()

    shapes = build_shape_grid()
    if args.only:
        shapes = [s for s in shapes if args.only in f"{s['model']}_{s['op']}"]
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {}
        for shape in shapes:
            tvsim_core = run_tvsim_leg(shape)
            futures[pool.submit(run_timeloop_leg, shape, RUN_DIR)] = (shape, tvsim_core)
        for future, (shape, tvsim_core) in futures.items():
            timeloop = future.result()
            row = compare(shape, tvsim_core, timeloop)
            rows.append(row)
            print(
                f"{shape['model']} {shape['op']} M={shape['m']} N={shape['n']} K={shape['k']} "
                f"tvsim_core={row['tvsim_cycles']} timeloop={row['timeloop_cycles']} "
                f"APE={row['ape_percent']:.3f}% residual_APE={row['residual_ape_percent']:.4f}% "
                f"counts_match={row['counts_match']}",
                flush=True,
            )

    apes = sorted(r["ape_percent"] for r in rows)
    residuals = sorted(r["residual_ape_percent"] for r in rows)
    n = len(rows)
    mape = sum(apes) / n
    p90 = apes[math.ceil(0.9 * n) - 1]
    residual_mape = sum(residuals) / n
    residual_p90 = residuals[math.ceil(0.9 * n) - 1]

    # Regression tvsim_core = a * timeloop + b over the raw pairs.
    xs = [r["timeloop_cycles"] for r in rows]
    ys = [r["tvsim_cycles"] for r in rows]
    x_bar = sum(xs) / n
    y_bar = sum(ys) / n
    sxx = sum((x - x_bar) ** 2 for x in xs)
    sxy = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = y_bar - slope * x_bar
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    r_squared = 1.0 - ss_res / ss_tot

    offsets = [r["cycle_offset"] for r in rows]
    offset_matches = sum(
        1 for r in rows if r["cycle_offset"] == r["expected_fill_drain_offset"]
    )
    counts_all_match = all(r["counts_match"] for r in rows)
    passes = residual_mape <= 1.0 and counts_all_match

    result = {
        "evidence_status": "component_agreement_not_silicon_validation",
        "timeloop_version": _timeloop_version(),
        "dataflow": "output_stationary",
        "array": f"{ARRAY}x{ARRAY}",
        "pass_criterion": (
            "cycle delta structurally explainable: residual MAPE <= 1% after "
            "subtracting the analytic fill/drain offset (126 cycles per 64x64 "
            "output tile), and exact buffer access-count match at GlobalBuffer"
        ),
        "n": n,
        "raw": {
            "mape_percent": mape,
            "p90_ape_percent": p90,
            "max_ape_percent": apes[-1],
        },
        "offset_analysis": {
            "expected_offset_model": "tvsim_core - timeloop = (R-1 + C-1) * M_tiles * N_tiles",
            "rows_with_exact_expected_offset": offset_matches,
            "residual_mape_percent": residual_mape,
            "residual_p90_percent": residual_p90,
            "residual_max_percent": residuals[-1],
            "regression": {
                "slope": slope,
                "intercept_cycles": intercept,
                "r_squared": r_squared,
            },
        },
        "counts_all_match": counts_all_match,
        "passes": passes,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"MAPE={mape:.3f}% p90={p90:.3f}% residual_MAPE={residual_mape:.4f}% "
          f"counts_all_match={counts_all_match} PASS={passes} -> {args.output}")


def _timeloop_version() -> str:
    git_dir = TIMELOOP_DIR / "timeloop" / ".git"
    try:
        commit = subprocess.run(
            ["git", f"--git-dir={git_dir}", "log", "-1", "--format=%H %cs"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        commit = "unknown"
    return f"NVlabs/timeloop master {commit} (built with --with-isl, barvinok 0.41.6)"


if __name__ == "__main__":
    main()
