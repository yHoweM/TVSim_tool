#!/usr/bin/env python3
"""Verify, synthesize, and time the fully pipelined 64-input BF16 D-tree."""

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

from model_validation.runners.asap7_calibration.operator_reference import dtree64_reference
from tvsim_core.area.asap7 import DEFAULT_YOSYS, run_asap7_synthesis
from tvsim_core.area.asap7_sta import DEFAULT_OPENSTA, run_asap7_sta

RTL = Path(__file__).resolve().parent / "rtl"
OUT = ROOT / "model_validation" / "evidence" / "asap7" / "dtree64"
RTL_FILES = [RTL / "bf16_dtree64.sv", RTL / "fp8_e4m3_mul_bf16.sv", RTL / "bf16_add_comb.sv"]
ABC_SPEED_SCRIPT = Path(__file__).resolve().parent / "abc_speed.script"


def packed(values: list[int]) -> int:
    result = 0
    for index, value in enumerate(values):
        result |= (value & 0xFF) << (8 * index)
    return result


def vectors() -> list[tuple[int, int, int]]:
    one = 0x38
    directed = [
        ([one] * 64, [one] * 64),
        ([one if i % 2 == 0 else one | 0x80 for i in range(64)], [one] * 64),
        ([0] * 64, [one] * 64),
        ([0x80] * 64, [one] * 64),
        ([0x7F] + [one] * 63, [one] * 64),
        ([one] * 64, [one] * 63 + [one | 0x80]),
        ([0x01] * 64, [0x01] * 64),
        ([0x7E] * 64, [0x7E] * 64),
    ]
    rng = random.Random(0xD7EEE)
    directed.extend(
        ([rng.getrandbits(8) for _ in range(64)], [rng.getrandbits(8) for _ in range(64)])
        for _ in range(256)
    )
    return [(packed(a), packed(b), dtree64_reference(a, b)) for a, b in directed]


def write_hex(path: Path, values: list[int]) -> None:
    path.write_text("".join(f"{value:x}\n" for value in values), encoding="utf-8")


def testbench(count: int, workdir: Path) -> str:
    return f"""`timescale 1ns/1ps
module tb;
    localparam int N = {count};
    logic clk = 0, rst_n = 0, in_valid = 0;
    logic [511:0] a, b;
    logic [15:0] y;
    logic out_valid;
    logic [511:0] av [0:N-1], bv [0:N-1];
    logic [15:0] expected [0:N-1], actual [0:N-1];
    integer i, actual_count;
    bf16_dtree64 dut (.*);
    always #5 clk = ~clk;
    always @(posedge clk) begin
        #1;
        if (out_valid) begin
            actual[actual_count] = y;
            actual_count = actual_count + 1;
        end
    end
    initial begin
        actual_count = 0;
        $readmemh({json.dumps(str((workdir / 'a.hex').resolve()))}, av);
        $readmemh({json.dumps(str((workdir / 'b.hex').resolve()))}, bv);
        $readmemh({json.dumps(str((workdir / 'expected.hex').resolve()))}, expected);
        repeat (2) @(posedge clk); rst_n = 1;
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk); a = av[i]; b = bv[i]; in_valid = 1;
        end
        @(negedge clk); in_valid = 0;
        repeat (10) @(posedge clk);
        if (actual_count != N) begin
            $display("DTREE COUNT MISMATCH got=%0d expected=%0d", actual_count, N);
            $fatal(1);
        end
        for (i = 0; i < N; i = i + 1) begin
            if (actual[i] !== expected[i]) begin
                $display("DTREE MISMATCH index=%0d got=%h expected=%h", i, actual[i], expected[i]);
                $fatal(1);
            end
        end
        $display("PASS %0d D-tree operations at II=1", N);
        $finish;
    end
endmodule
"""


def verify(workdir: Path, verilator: str) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    records = vectors()
    write_hex(workdir / "a.hex", [r[0] for r in records])
    write_hex(workdir / "b.hex", [r[1] for r in records])
    write_hex(workdir / "expected.hex", [r[2] for r in records])
    tb = workdir / "tb.sv"
    tb.write_text(testbench(len(records), workdir), encoding="utf-8")
    build = subprocess.run(
        [verilator, "--binary", "--timing", "--Wno-fatal", "--Mdir", "obj",
         "--top-module", "tb", "-o", "sim", *map(str, RTL_FILES), str(tb)],
        cwd=workdir, capture_output=True, text=True, check=False, timeout=300,
    )
    (workdir / "verilator_build.log").write_text(build.stdout + build.stderr)
    if build.returncode:
        raise RuntimeError(f"D-tree Verilator build failed: {workdir / 'verilator_build.log'}")
    run = subprocess.run(
        [str(workdir / "obj" / "sim")], cwd=workdir,
        capture_output=True, text=True, check=False, timeout=300,
    )
    (workdir / "verilator_run.log").write_text(run.stdout + run.stderr)
    if run.returncode:
        raise RuntimeError(f"D-tree verification failed: {workdir / 'verilator_run.log'}")
    return {"vectors": len(records), "passed": True, "latency_cycles": 7, "initiation_interval": 1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=OUT)
    parser.add_argument("--verilator", default="verilator")
    parser.add_argument("--yosys", type=Path, default=DEFAULT_YOSYS)
    parser.add_argument("--opensta", type=Path, default=DEFAULT_OPENSTA)
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--skip-synthesis", action="store_true")
    parser.add_argument("--skip-sta", action="store_true")
    args = parser.parse_args()
    if args.skip_synthesis and not args.skip_sta:
        parser.error("--skip-synthesis requires --skip-sta")

    verification = None if args.skip_verification else verify(args.workdir, args.verilator)
    if verification:
        print(f"dtree64: PASS {verification['vectors']} vectors at II=1", flush=True)
    synthesis = sta = None
    if not args.skip_synthesis:
        synthesis = run_asap7_synthesis(
            RTL_FILES, "bf16_dtree64", args.workdir, yosys=args.yosys,
            abc_script=ABC_SPEED_SCRIPT, abc_delay_ps=2000.0, flatten=False,
        )
        print(f"dtree64: {synthesis['cell_count']} cells, {synthesis['area_um2']:.6f} um2", flush=True)
        if not args.skip_sta:
            sta = run_asap7_sta(
                "bf16_dtree64", args.workdir, True, opensta=args.opensta,
                data_ports=("rst_n", "in_valid", "a", "b"),
            )
            print(f"dtree64: slack={sta['worst_slack_ns']:.6f} ns, {'PASS' if sta['timing_pass'] else 'FAIL'}", flush=True)

    payload = {
        "schema": "tvsim.asap7.dtree64_calibration.v1",
        "contract": "64 E4M3FN pairs; exact BF16 products; six BF16 RNE reduction levels; seven-cycle II=1 pipeline",
        "operator_counts": {"fp8_e4m3_mul_bf16": 64, "bf16_add_comb": 63, "registered_reduction_levels": 6},
        "verification": verification,
        "synthesis": synthesis,
        "post_synthesis_sta": sta,
        "limitations": [
            "Reduction is a fixed binary tree with BF16 rounding at every adder, not an exact wide accumulator",
            "Area and STA are post-synthesis with ideal wires; P&R, clock tree and foundry signoff are excluded",
        ],
    }
    args.workdir.mkdir(parents=True, exist_ok=True)
    output = args.workdir / "dtree64_results.json"
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
