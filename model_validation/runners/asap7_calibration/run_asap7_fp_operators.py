#!/usr/bin/env python3
"""Verify and synthesize the FP8-multiplier/BF16-adder/BF16-divider RTL."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_validation.runners.asap7_calibration.operator_reference import (
    bf16_add_reference,
    bf16_div_reference,
    fp8_mul_reference,
)
from tvsim_core.area.asap7 import DEFAULT_YOSYS, run_asap7_synthesis
from tvsim_core.area.asap7_sta import DEFAULT_OPENSTA, run_asap7_sta

RTL_DIR = Path(__file__).resolve().parent / "rtl"
OUT_DIR = ROOT / "model_validation" / "evidence" / "asap7" / "fp_operators"
OPERATORS = {
    "fp8_e4m3_mul_bf16": (fp8_mul_reference, 8, True),
    "bf16_add_comb": (bf16_add_reference, 16, False),
    "bf16_div_1cycle": (bf16_div_reference, 16, True),
}


def _write_hex(path: Path, values: list[int]) -> None:
    path.write_text("".join(f"{value:x}\n" for value in values), encoding="utf-8")


def vectors(name: str) -> tuple[list[int], list[int], list[int]]:
    if name == "fp8_e4m3_mul_bf16":
        a = [value for value in range(256) for _ in range(256)]
        b = list(range(256)) * 256
    else:
        special = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x0081,
            0x3F80, 0xBF80, 0x4000, 0x3F81, 0x7F7F, 0xFF7F,
            0x7F80, 0xFF80, 0x7FC0, 0x7FFF,
        ]
        pairs = [(a, b) for a in special for b in special]
        rng = random.Random(0xA5A7 if name == "bf16_add_comb" else 0xD1F1DE)
        pairs.extend((rng.getrandbits(16), rng.getrandbits(16)) for _ in range(4096))
        pairs.extend(
            [
                (0x3F80, 0x3F80), (0x3F80, 0xBF80), (0x3F80, 0x3380),
                (0x3F80, 0x33C0), (0x0080, 0x007F), (0x0080, 0x8001),
            ]
        )
        a, b = zip(*pairs)
        a, b = list(a), list(b)
    reference = OPERATORS[name][0]
    expected = [reference(x, y) for x, y in zip(a, b)]
    return a, b, expected


def testbench(name: str, count: int, workdir: Path) -> str:
    registered = OPERATORS[name][2]
    declarations = """
    logic [15:0] a;
    logic [15:0] b;
    logic [15:0] expected [0:N-1];
    logic [15:0] y;
"""
    if OPERATORS[name][1] == 8:
        declarations = declarations.replace("logic [15:0] a;", "logic [7:0] a;")
        declarations = declarations.replace("logic [15:0] b;", "logic [7:0] b;")
    clock = "logic clk = 0;\nalways #5 clk = ~clk;" if registered else ""
    clock_port = "clk," if registered else ""
    if registered:
        loop = """
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk); a = av[i]; b = bv[i];
            @(posedge clk); #1;
            if (y !== expected[i]) begin
                $display("MISMATCH index=%0d a=%h b=%h got=%h expected=%h", i, av[i], bv[i], y, expected[i]);
                $fatal(1);
            end
        end
"""
    else:
        loop = """
        for (i = 0; i < N; i = i + 1) begin
            a = av[i]; b = bv[i]; #1;
            if (y !== expected[i]) begin
                $display("MISMATCH index=%0d a=%h b=%h got=%h expected=%h", i, av[i], bv[i], y, expected[i]);
                $fatal(1);
            end
        end
"""
    return f"""`timescale 1ns/1ps
module tb;
    localparam int N = {count};
    {declarations}
    logic [15:0] av [0:N-1];
    logic [15:0] bv [0:N-1];
    integer i;
    {clock}
    {name} dut ({clock_port} a, b, y);
    initial begin
        $readmemh({json.dumps(str((workdir / 'a.hex').resolve()))}, av);
        $readmemh({json.dumps(str((workdir / 'b.hex').resolve()))}, bv);
        $readmemh({json.dumps(str((workdir / 'expected.hex').resolve()))}, expected);
        {loop}
        $display("PASS %0d vectors", N);
        $finish;
    end
endmodule
"""


def verify(name: str, workdir: Path, verilator: str) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    a, b, expected = vectors(name)
    _write_hex(workdir / "a.hex", a)
    _write_hex(workdir / "b.hex", b)
    _write_hex(workdir / "expected.hex", expected)
    tb_path = workdir / "tb.sv"
    tb_path.write_text(testbench(name, len(a), workdir), encoding="utf-8")
    command = [
        verilator, "--binary", "--timing", "--Wno-fatal", "--Mdir", "obj",
        "--top-module", "tb", "-o", "sim", str(RTL_DIR / f"{name}.sv"), str(tb_path),
    ]
    build = subprocess.run(command, cwd=workdir, capture_output=True, text=True, check=False, timeout=300)
    (workdir / "verilator_build.log").write_text(build.stdout + build.stderr)
    if build.returncode != 0:
        raise RuntimeError(f"Verilator build failed for {name}; see {workdir / 'verilator_build.log'}")
    run = subprocess.run([str(workdir / "obj" / "sim")], cwd=workdir, capture_output=True, text=True, check=False, timeout=300)
    (workdir / "verilator_run.log").write_text(run.stdout + run.stderr)
    if run.returncode != 0:
        raise RuntimeError(f"RTL verification failed for {name}; see {workdir / 'verilator_run.log'}")
    return {"vectors": len(a), "passed": True, "log": run.stdout.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator", choices=(*OPERATORS, "all"), default="all")
    parser.add_argument("--workdir", type=Path, default=OUT_DIR)
    parser.add_argument("--yosys", type=Path, default=DEFAULT_YOSYS)
    parser.add_argument("--verilator", default="verilator")
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--skip-synthesis", action="store_true")
    parser.add_argument("--skip-sta", action="store_true")
    parser.add_argument("--opensta", type=Path, default=DEFAULT_OPENSTA)
    parser.add_argument("--clock-period-ns", type=float, default=2.0)
    args = parser.parse_args()
    if args.skip_synthesis and not args.skip_sta:
        parser.error("--skip-synthesis requires --skip-sta")

    selected = tuple(OPERATORS) if args.operator == "all" else (args.operator,)
    results = []
    for name in selected:
        verification = None if args.skip_verification else verify(name, args.workdir / name, args.verilator)
        if verification:
            print(f"{name}: PASS {verification['vectors']} vectors", flush=True)
        synthesis = None
        sta = None
        if not args.skip_synthesis:
            synthesis = run_asap7_synthesis(
                [RTL_DIR / f"{name}.sv"], name, args.workdir / name, yosys=args.yosys
            )
            print(
                f"{name}: {synthesis['cell_count']} cells, "
                f"{synthesis['area_um2']:.6f} um2", flush=True,
            )
            if not args.skip_sta:
                sta = run_asap7_sta(
                    name, args.workdir / name, OPERATORS[name][2],
                    clock_period_ns=args.clock_period_ns, opensta=args.opensta,
                )
                print(
                    f"{name}: WNS={sta['wns_ns']:.6f} ns, "
                    f"slack={sta['worst_slack_ns']:.6f} ns, "
                    f"{'PASS' if sta['timing_pass'] else 'FAIL'}", flush=True,
                )
        results.append({
            "operator": name, "verification": verification,
            "synthesis": synthesis, "post_synthesis_sta": sta,
        })

    payload = {
        "schema": "tvsim.asap7.fp_operator_calibration.v1",
        "arithmetic_contract": {
            "multiplier": "E4M3FN inputs, exact BF16 product, one registered cycle",
            "adder": "BF16 input/output, combinational, round-to-nearest-even",
            "divider": "BF16 input/output, one registered cycle, round-to-nearest-even",
            "nan_output": "canonical BF16 quiet NaN 0x7fc0",
        },
        "results": results,
        "limitations": [
            "Area is post-synthesis standard-cell area without P&R or timing closure",
            "STA uses post-synthesis ideal wires, not post-route parasitics or signoff",
            "One-cycle registered operators require the reported STA check at the target frequency",
            "The FP8 multiplier emits BF16 exactly and does not perform an FP8 output quantization",
        ],
    }
    args.workdir.mkdir(parents=True, exist_ok=True)
    output = args.workdir / "fp_operator_results.json"
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
