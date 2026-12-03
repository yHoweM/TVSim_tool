#!/usr/bin/env python3
"""Verify, synthesize, and time the BF16 vector-lane and pipelined SFU probes."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_validation.runners.asap7_calibration.operator_reference import (
    bf16_add_reference,
    bf16_max_reference,
    bf16_mul_reference,
    bf16_value,
    fp8_e4m3_value,
    bf16_from_value,
)
from model_validation.runners.asap7_calibration.sfu_model import (
    OP_EXP,
    OP_RECIP,
    OP_RSQRT,
    sfu_reference,
    sfu_true_value,
)
from tvsim_core.area.asap7 import DEFAULT_YOSYS, run_asap7_synthesis
from tvsim_core.area.asap7_sta import DEFAULT_OPENSTA, run_asap7_sta

RTL = Path(__file__).resolve().parent / "rtl"
OUT = ROOT / "model_validation" / "evidence" / "asap7" / "vector_sfu"
ELEMS = 128
VECTOR_RTL = [
    RTL / "bf16_vector_lane.sv", RTL / "bf16_add_comb.sv",
    RTL / "bf16_mul_comb.sv", RTL / "bf16_max_comb.sv",
    RTL / "fp8_e4m3_to_bf16_comb.sv",
]
SFU_RTL = [RTL / "bf16_sfu_3stage.sv", RTL / "bf16_mul_comb.sv", RTL / "bf16_add_comb.sv"]
SFU4_RTL = [RTL / "bf16_sfu_4stage.sv", RTL / "bf16_mul_comb.sv", RTL / "bf16_add_comb.sv"]
SFU5_RTL = [RTL / "bf16_sfu_5stage.sv", RTL / "bf16_mul_comb.sv", RTL / "bf16_add_comb.sv"]
ABC_SPEED_SCRIPT = Path(__file__).resolve().parent / "abc_speed.script"


def write_hex(path: Path, values: list[int]) -> None:
    path.write_text("".join(f"{value:x}\n" for value in values), encoding="utf-8")


def packed(values: list[int], bits: int) -> int:
    result = 0
    for index, value in enumerate(values):
        result |= (value & ((1 << bits) - 1)) << (index * bits)
    return result


def reduction_reference(values: list[int]) -> int:
    level = values[:]
    while len(level) > 1:
        level = [bf16_add_reference(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def vector_vectors() -> list[dict]:
    rng = random.Random(0xB16E)
    records = []
    current_y = 0
    for op in range(6):
        for _ in range(8):
            a_values = [rng.getrandbits(16) for _ in range(ELEMS)]
            b_values = [rng.getrandbits(16) for _ in range(ELEMS)]
            fp8_values = [rng.getrandbits(8) for _ in range(ELEMS)]
            a, b = packed(a_values, 16), packed(b_values, 16)
            fp8_a = packed(fp8_values, 8)
            if op == 0:
                expected = packed([bf16_add_reference(x, y) for x, y in zip(a_values, b_values)], 16)
            elif op == 1:
                expected = packed([bf16_mul_reference(x, y) for x, y in zip(a_values, b_values)], 16)
            elif op == 2:
                expected = packed([bf16_max_reference(x, y) for x, y in zip(a_values, b_values)], 16)
            elif op == 3:
                expected = packed([
                    bf16_add_reference(bf16_mul_reference(x, y), current_y >> (16 * i) & 0xFFFF)
                    for i, (x, y) in enumerate(zip(a_values, b_values))
                ], 16)
            elif op == 5:
                expected = packed([
                    0x7FC0 if fp8_e4m3_value(x) is None else
                    ((x & 0x80) << 8 if fp8_e4m3_value(x) == 0 else bf16_from_value(fp8_e4m3_value(x)))
                    for x in fp8_values
                ], 16)
            else:
                expected = 0
            reduce_expected = reduction_reference(a_values)
            records.append({
                "op": op, "a": a, "b": b, "fp8_a": fp8_a,
                "expected": expected, "reduce_expected": reduce_expected,
            })
            if op != 4:
                current_y = expected
    return records


def mac_stream_vectors(initial_y: int) -> list[dict]:
    rng = random.Random(0xBEEF)
    records = []
    current_y = initial_y
    for _ in range(8):
        a_values = [rng.getrandbits(16) for _ in range(ELEMS)]
        b_values = [rng.getrandbits(16) for _ in range(ELEMS)]
        current_y = packed([
            bf16_add_reference(
                bf16_mul_reference(x, y), current_y >> (16 * i) & 0xFFFF
            )
            for i, (x, y) in enumerate(zip(a_values, b_values))
        ], 16)
        records.append({
            "a": packed(a_values, 16), "b": packed(b_values, 16),
            "expected": current_y,
        })
    return records


def vector_testbench(records: list[dict], workdir: Path) -> str:
    count = len(records)
    return f"""`timescale 1ns/1ps
module tb;
    localparam int N = {count};
    localparam int M = 8;
    logic clk = 0, rst_n = 0, in_valid = 0, mac_active = 0;
    logic [2:0] op;
    logic [1023:0] fp8_a;
    logic [2047:0] a, b, y;
    logic y_valid, reduce_valid;
    logic [15:0] reduce_y;
    logic [2:0] ops [0:N-1];
    logic [1023:0] fp8s [0:N-1];
    logic [2047:0] av [0:N-1], bv [0:N-1], expected [0:N-1];
    logic [15:0] reduce_expected [0:N-1];
    logic [2047:0] mac_av [0:M-1], mac_bv [0:M-1];
    logic [2047:0] mac_expected [0:M-1], mac_actual [0:M-1];
    integer i, wait_cycles, mac_count;
    bf16_vector_lane dut (.*);
    always #5 clk = ~clk;
    always @(posedge clk) begin
        if (mac_active && y_valid) begin
            mac_actual[mac_count] = y;
            mac_count = mac_count + 1;
        end
    end
    initial begin
        mac_count = 0;
        $readmemh({json.dumps(str((workdir / 'ops.hex').resolve()))}, ops);
        $readmemh({json.dumps(str((workdir / 'fp8.hex').resolve()))}, fp8s);
        $readmemh({json.dumps(str((workdir / 'a.hex').resolve()))}, av);
        $readmemh({json.dumps(str((workdir / 'b.hex').resolve()))}, bv);
        $readmemh({json.dumps(str((workdir / 'expected.hex').resolve()))}, expected);
        $readmemh({json.dumps(str((workdir / 'reduce_expected.hex').resolve()))}, reduce_expected);
        $readmemh({json.dumps(str((workdir / 'mac_a.hex').resolve()))}, mac_av);
        $readmemh({json.dumps(str((workdir / 'mac_b.hex').resolve()))}, mac_bv);
        $readmemh({json.dumps(str((workdir / 'mac_expected.hex').resolve()))}, mac_expected);
        repeat (2) @(posedge clk); rst_n = 1;
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk);
            op = ops[i]; fp8_a = fp8s[i]; a = av[i]; b = bv[i]; in_valid = 1;
            @(posedge clk); #1;
            @(negedge clk); in_valid = 0;
            if (ops[i] == 4) begin
                wait_cycles = 0;
                while (!reduce_valid && wait_cycles < 16) begin
                    @(posedge clk); #1; wait_cycles = wait_cycles + 1;
                end
                if (!reduce_valid || reduce_y !== reduce_expected[i]) begin
                    $display("REDUCE MISMATCH index=%0d got=%h expected=%h", i, reduce_y, reduce_expected[i]);
                    $fatal(1);
                end
            end else begin
                wait_cycles = 0;
                while (!y_valid && wait_cycles < 4) begin
                    @(posedge clk); #1; wait_cycles = wait_cycles + 1;
                end
                if (!y_valid || y !== expected[i]) begin
                    $display("VECTOR MISMATCH index=%0d op=%0d got=%h expected=%h", i, ops[i], y, expected[i]);
                    $fatal(1);
                end
            end
        end
        repeat (3) @(posedge clk); #1;
        mac_active = 1;
        for (i = 0; i < M; i = i + 1) begin
            @(negedge clk); op = 3; a = mac_av[i]; b = mac_bv[i]; in_valid = 1;
        end
        @(negedge clk); in_valid = 0;
        wait_cycles = 0;
        while (mac_count < M && wait_cycles < 16) begin
            @(posedge clk); #1; wait_cycles = wait_cycles + 1;
        end
        mac_active = 0;
        if (mac_count != M) begin
            $display("MAC STREAM COUNT MISMATCH got=%0d expected=%0d", mac_count, M);
            $fatal(1);
        end
        for (i = 0; i < M; i = i + 1) begin
            if (mac_actual[i] !== mac_expected[i]) begin
                $display("MAC STREAM MISMATCH index=%0d got=%h expected=%h", i, mac_actual[i], mac_expected[i]);
                $fatal(1);
            end
        end
        $display("PASS %0d vector operations plus %0d streamed MACs", N, M);
        $finish;
    end
endmodule
"""


def verify_vector(workdir: Path, verilator: str) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    records = vector_vectors()
    mac_records = mac_stream_vectors(records[-1]["expected"])
    for name, values in (
        ("ops", [r["op"] for r in records]),
        ("fp8", [r["fp8_a"] for r in records]),
        ("a", [r["a"] for r in records]),
        ("b", [r["b"] for r in records]),
        ("expected", [r["expected"] for r in records]),
        ("reduce_expected", [r["reduce_expected"] for r in records]),
        ("mac_a", [r["a"] for r in mac_records]),
        ("mac_b", [r["b"] for r in mac_records]),
        ("mac_expected", [r["expected"] for r in mac_records]),
    ):
        write_hex(workdir / f"{name}.hex", values)
    tb = workdir / "tb.sv"
    tb.write_text(vector_testbench(records, workdir), encoding="utf-8")
    build_cmd = [verilator, "--binary", "--timing", "--Wno-fatal", "--Mdir", "obj",
                 "--top-module", "tb", "-o", "sim", *map(str, VECTOR_RTL), str(tb)]
    build = subprocess.run(build_cmd, cwd=workdir, capture_output=True, text=True, timeout=300)
    (workdir / "verilator_build.log").write_text(build.stdout + build.stderr)
    if build.returncode:
        raise RuntimeError(f"vector-lane Verilator build failed: {workdir / 'verilator_build.log'}")
    run = subprocess.run([str(workdir / "obj" / "sim")], capture_output=True, text=True, timeout=300)
    (workdir / "verilator_run.log").write_text(run.stdout + run.stderr)
    if run.returncode:
        raise RuntimeError(f"vector-lane verification failed: {workdir / 'verilator_run.log'}")
    return {
        "operations": len(records) + len(mac_records), "passed": True,
        "elementwise_latency_cycles": 2,
        "streamed_mac_operations": len(mac_records), "streamed_mac_ii": 1,
    }


def sfu_vectors() -> list[tuple[int, int, int]]:
    special = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x0080,
               0x3F80, 0xBF80, 0x4000, 0x4040, 0x3F00, 0xC200]
    records = []
    for op in (OP_EXP, OP_RECIP, OP_RSQRT):
        records.extend((x, op, sfu_reference(x, op)) for x in special)
        rng = random.Random(0x5F00 + op)
        if op == OP_EXP:
            values = [rng.uniform(-32, 31.75) for _ in range(512)]
            inputs = [bf16_from_value(__import__('fractions').Fraction.from_float(x)) for x in values]
        elif op == OP_RECIP:
            inputs = [rng.getrandbits(16) for _ in range(512)]
        else:
            inputs = [rng.getrandbits(15) for _ in range(512)]
        records.extend((x, op, sfu_reference(x, op)) for x in inputs)
    return records


def sfu_testbench(records: list[tuple[int, int, int]], workdir: Path) -> str:
    count = len(records)
    return f"""`timescale 1ns/1ps
module tb;
    localparam int N = {count};
    logic clk = 0, rst_n = 0, in_valid = 0;
    logic [1:0] op;
    logic [15:0] x, y;
    logic out_valid;
    logic [15:0] xv [0:N-1], expected [0:N-1], actual [0:N-1];
    logic [1:0] ops [0:N-1];
    integer i, actual_count;
    bf16_sfu_3stage dut (.*);
    always #5 clk = ~clk;
    always @(posedge clk) begin
        if (out_valid) begin
            actual[actual_count] = y;
            actual_count = actual_count + 1;
        end
    end
    initial begin
        actual_count = 0;
        $readmemh({json.dumps(str((workdir / 'x.hex').resolve()))}, xv);
        $readmemh({json.dumps(str((workdir / 'ops.hex').resolve()))}, ops);
        $readmemh({json.dumps(str((workdir / 'expected.hex').resolve()))}, expected);
        repeat (2) @(posedge clk); rst_n = 1;
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk); x = xv[i]; op = ops[i]; in_valid = 1;
        end
        @(negedge clk); in_valid = 0;
        repeat (6) @(posedge clk);
        if (actual_count != N) begin
            $display("SFU COUNT MISMATCH got=%0d expected=%0d", actual_count, N);
            $fatal(1);
        end
        for (i = 0; i < N; i = i + 1) begin
            if (actual[i] !== expected[i]) begin
                $display("SFU MISMATCH index=%0d op=%0d x=%h got=%h expected=%h",
                         i, ops[i], xv[i], actual[i], expected[i]);
                $fatal(1);
            end
        end
        $display("PASS %0d SFU operations at II=1", N);
        $finish;
    end
endmodule
"""


def verify_sfu(workdir: Path, verilator: str, top: str = "bf16_sfu_3stage") -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    records = sfu_vectors()
    write_hex(workdir / "x.hex", [r[0] for r in records])
    write_hex(workdir / "ops.hex", [r[1] for r in records])
    write_hex(workdir / "expected.hex", [r[2] for r in records])
    tb = workdir / "tb.sv"
    tb.write_text(
        sfu_testbench(records, workdir).replace("bf16_sfu_3stage dut", f"{top} dut"),
        encoding="utf-8",
    )
    rtl = (SFU5_RTL if top == "bf16_sfu_5stage" else
           SFU4_RTL if top == "bf16_sfu_4stage" else SFU_RTL)
    build_cmd = [verilator, "--binary", "--timing", "--Wno-fatal", "--Mdir", "obj",
                 "--top-module", "tb", "-o", "sim", f"-I{RTL}", *map(str, rtl), str(tb)]
    build = subprocess.run(build_cmd, cwd=workdir, capture_output=True, text=True, timeout=300)
    (workdir / "verilator_build.log").write_text(build.stdout + build.stderr)
    if build.returncode:
        raise RuntimeError(f"SFU Verilator build failed: {workdir / 'verilator_build.log'}")
    run = subprocess.run([str(workdir / "obj" / "sim")], capture_output=True, text=True, timeout=300)
    (workdir / "verilator_run.log").write_text(run.stdout + run.stderr)
    if run.returncode:
        raise RuntimeError(f"SFU verification failed: {workdir / 'verilator_run.log'}")

    max_relative = {OP_EXP: 0.0, OP_RECIP: 0.0, OP_RSQRT: 0.0}
    for bits, op, result in records:
        try:
            expected = sfu_true_value(bits, op)
            actual = float(bf16_value(result))
            if math.isfinite(expected) and math.isfinite(actual) and abs(expected) > 1e-30:
                error = abs(actual - expected) / abs(expected)
                max_relative[op] = max(max_relative[op], error)
        except (ValueError, OverflowError, ZeroDivisionError):
            pass
    return {
        "operations": len(records), "passed": True, "initiation_interval": 1,
        "max_relative_error_by_op": {
            "exp": max_relative[OP_EXP], "recip": max_relative[OP_RECIP],
            "rsqrt": max_relative[OP_RSQRT],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator", choices=("vector", "sfu", "sfu4", "sfu5", "all"), default="all")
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

    selected = ("vector", "sfu", "sfu4", "sfu5") if args.operator == "all" else (args.operator,)
    results = []
    for name in selected:
        workdir = args.workdir / name
        top = {
            "vector": "bf16_vector_lane", "sfu": "bf16_sfu_3stage",
            "sfu4": "bf16_sfu_4stage", "sfu5": "bf16_sfu_5stage",
        }[name]
        verification = None
        if not args.skip_verification:
            verification = verify_vector(workdir, args.verilator) if name == "vector" else verify_sfu(workdir, args.verilator, top)
            print(f"{name}: verification PASS", flush=True)
        synthesis = sta = None
        if not args.skip_synthesis:
            rtl = (VECTOR_RTL if name == "vector" else
                   SFU5_RTL if name == "sfu5" else
                   SFU4_RTL if name == "sfu4" else SFU_RTL)
            synthesis = run_asap7_synthesis(
                rtl, top, workdir, yosys=args.yosys,
                abc_script=ABC_SPEED_SCRIPT if name in {"vector", "sfu5"} else None,
                abc_delay_ps=2000.0 if name in {"vector", "sfu5"} else None,
                flatten=name != "vector",
            )
            print(f"{name}: {synthesis['cell_count']} cells, {synthesis['area_um2']:.6f} um2", flush=True)
            if not args.skip_sta:
                ports = ("rst_n", "in_valid", "op", "fp8_a", "a", "b") if name == "vector" else ("rst_n", "in_valid", "op", "x")
                sta = run_asap7_sta(top, workdir, True, opensta=args.opensta, data_ports=ports)
                print(f"{name}: slack={sta['worst_slack_ns']:.6f} ns, {'PASS' if sta['timing_pass'] else 'FAIL'}", flush=True)
        results.append({"operator": name, "verification": verification, "synthesis": synthesis, "post_synthesis_sta": sta})

    payload = {
        "schema": "tvsim.asap7.vector_sfu_calibration.v1",
        "vector_contract": "128 BF16 elements; two 2048-bit operand registers; two-cycle II=1 add/mul/max/MAC/FP8-convert plus pipelined reduction",
        "sfu_contract": "Three/four/five-stage II=1 exp/recip/rsqrt LUT-interpolation pipelines; approximation error is measured",
        "results": results,
        "limitations": [
            "Vector MAC is multiply-then-add with two BF16 roundings, not a single-rounding fused FMA",
            "SFU exp clamps outside [-32,31.75]; recip/rsqrt scaling flushes on exponent underflow",
            "Area and STA are post-synthesis, without P&R, parasitics or foundry signoff",
        ],
    }
    args.workdir.mkdir(parents=True, exist_ok=True)
    output = args.workdir / "vector_sfu_results.json"
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
