#!/usr/bin/env python3
"""Validate TVSim against EdgeDRNN RTL and MiniZed measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.targets.edgedrnn import (
    EdgeDRNNHardware,
    EdgeDRNNWorkload,
    run_edgedrnn_full_event,
)


REFERENCE_PATH = ROOT / "model_validation/reference_data/edgedrnn_system_reference.json"
EVIDENCE_PATH = ROOT / "model_validation/evidence/tvsim1_wan/edgedrnn_system_validation.json"
EXPECTED_REPOSITORY_COMMIT = "2f57fc6fdd81953e099e39628cec7316ff80bd38"


def _fraction(value: str | float | int) -> Fraction:
    return Fraction(str(value))


def equation8_cycles(row: dict[str, Any], input_size: int, pe_count: int) -> Fraction:
    """Independently evaluate the published EdgeDRNN Equation 8 in cycles."""

    layers = int(row["layers"])
    hidden = int(row["hidden_size"])
    active_x = 1 - _fraction(row["gamma_dx_percent"]) / 100
    active_h = 1 - _fraction(row["gamma_dh_percent"]) / 100
    x_weights = 3 * hidden * input_size + 3 * hidden * hidden * (layers - 1)
    h_weights = 3 * hidden * hidden * layers
    return (x_weights * active_x + h_weights * active_h) / pe_count + Fraction(
        3 * hidden, pe_count
    )


def _fraction_to_float(value: Fraction) -> float:
    return value.numerator / value.denominator


def _round_one_decimal(value: Fraction) -> float:
    decimal_value = Decimal(value.numerator) / Decimal(value.denominator)
    return float(decimal_value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _relative_error_percent(observed: float, reference: float) -> float:
    return 100.0 * (observed - reference) / reference


def _conservation_passed(conservation: dict[str, Any]) -> bool:
    checks = [
        value
        for key, value in conservation.items()
        if key.endswith("_exact") and value is not None
    ]
    return bool(checks) and all(checks)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_digest(root: Path, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _run_command(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def _patch_fixed_file_array(path: Path, declaration: str, entries: int) -> None:
    text = path.read_text(encoding="utf-8")
    replacement = declaration.replace("[]", f"[0:{entries - 1}]")
    if text.count(declaration) != 1:
        raise RuntimeError(f"expected one dynamic-array declaration in {path}")
    path.write_text(text.replace(declaration, replacement), encoding="utf-8")


def run_rtl_oracle(repository: Path) -> dict[str, Any]:
    """Run the public RTL testbench through a temporary Verilator adapter."""

    repository = repository.resolve()
    if not (repository / "hdl/edgedrnn.sv").is_file():
        raise FileNotFoundError(f"EdgeDRNN RTL not found under {repository}")
    commit_result = _run_command(["git", "rev-parse", "HEAD"], cwd=repository)
    commit = commit_result.stdout.strip()
    if commit_result.returncode or commit != EXPECTED_REPOSITORY_COMMIT:
        raise RuntimeError(
            f"expected EdgeDRNN commit {EXPECTED_REPOSITORY_COMMIT}, observed {commit!r}"
        )

    hdl_root = repository / "hdl"
    data_paths = {
        "input": hdl_root / "tb/edgedrnn_tb_stim.txt",
        "weight": hdl_root / "tb/edgedrnn_tb_params.txt",
        "gold": hdl_root / "tb/edgedrnn_tb_gold_rnn.txt",
    }
    entry_counts = {
        key: sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        for key, path in data_paths.items()
    }
    core_paths = [path for path in hdl_root.glob("*.sv") if path.name != "axis_fifo copy.sv"]
    core_paths.extend(hdl_root.glob("*.v"))
    core_paths.extend(hdl_root.glob("*.vh"))

    with tempfile.TemporaryDirectory(prefix="tvsim_core-edgedrnn-rtl-") as temp_name:
        temp_root = Path(temp_name)
        shutil.copytree(hdl_root, temp_root / "hdl")
        adapted_hdl = temp_root / "hdl"
        _patch_fixed_file_array(
            adapted_hdl / "tb/gen_input.sv",
            "logic [NUM_PE*ACT_BW-1:0] mem [];",
            entry_counts["input"],
        )
        _patch_fixed_file_array(
            adapted_hdl / "tb/gen_weight.sv",
            "logic [NUM_PE*W_BW-1:0] mem [];",
            entry_counts["weight"],
        )
        _patch_fixed_file_array(
            adapted_hdl / "tb/edgedrnn_tb.sv",
            "logic [NUM_PE*ACT_BW-1:0] gold [];",
            entry_counts["gold"],
        )
        weight_generator = adapted_hdl / "tb/gen_weight.sv"
        weight_generator_text = weight_generator.read_text(encoding="utf-8")
        random_valid = "m_axis_tvalid = $urandom(seed);"
        if weight_generator_text.count(random_valid) != 1:
            raise RuntimeError("expected one simulator-random weight-valid assignment")
        weight_generator.write_text(
            weight_generator_text.replace(random_valid, "m_axis_tvalid = 1'b1;"),
            encoding="utf-8",
        )
        testbench = adapted_hdl / "tb/edgedrnn_tb.sv"
        testbench_text = testbench.read_text(encoding="utf-8")
        instrumentation_anchor = "    // Count Total Cycles\n"
        instrumentation = """    // TVSim adapter: non-intrusive per-timestep timing counters.
    longint tvsim_oracle_timestep;
    longint tvsim_oracle_input_cycle;
    longint tvsim_oracle_weight_beats;
    longint tvsim_oracle_weight_beats_layer1;
    longint tvsim_oracle_weight_beats_layer2;
    longint tvsim_oracle_layer1_output_cycle;
    always_ff @ (posedge s_axi_aclk) begin
        if (!s_axi_aresetn) begin
            tvsim_oracle_timestep <= 0;
            tvsim_oracle_input_cycle <= 0;
            tvsim_oracle_weight_beats <= 0;
            tvsim_oracle_weight_beats_layer1 <= 0;
            tvsim_oracle_weight_beats_layer2 <= 0;
            tvsim_oracle_layer1_output_cycle <= 0;
        end else begin
            if (s_inp_axis_tvalid && s_inp_axis_tready) begin
                tvsim_oracle_input_cycle <= cycle_counter;
            end
            if (s_w_axis_tvalid && s_w_axis_tready) begin
                tvsim_oracle_weight_beats <= tvsim_oracle_weight_beats + 1;
                if (i_edgedrnn.ieu_hpc_curr_layer == 1) begin
                    tvsim_oracle_weight_beats_layer1 <= tvsim_oracle_weight_beats_layer1 + 1;
                end else if (i_edgedrnn.ieu_hpc_curr_layer == 2) begin
                    tvsim_oracle_weight_beats_layer2 <= tvsim_oracle_weight_beats_layer2 + 1;
                end
            end
            if (i_edgedrnn.act_axis_tvalid && i_edgedrnn.act_axis_tready &&
                i_edgedrnn.act_axis_tlast && i_edgedrnn.ieu_hpc_curr_layer == 1) begin
                tvsim_oracle_layer1_output_cycle <= cycle_counter;
            end
            if (m_out_axis_tvalid && m_out_axis_tready && m_out_axis_tlast) begin
                __TVSIM_ORACLE_DISPLAY__
                    tvsim_oracle_timestep, tvsim_oracle_input_cycle,
                    tvsim_oracle_layer1_output_cycle, cycle_counter,
                    tvsim_oracle_weight_beats + (s_w_axis_tvalid && s_w_axis_tready),
                    tvsim_oracle_weight_beats_layer1, tvsim_oracle_weight_beats_layer2);
                tvsim_oracle_timestep <= tvsim_oracle_timestep + 1;
                tvsim_oracle_weight_beats <= 0;
                tvsim_oracle_weight_beats_layer1 <= 0;
                tvsim_oracle_weight_beats_layer2 <= 0;
                tvsim_oracle_layer1_output_cycle <= 0;
            end
        end
    end

"""
        display_statement = (
            '$display("TVSIM_ORACLE timestep=%0d input_cycle=%0d '
            'layer1_output_cycle=%0d output_cycle=%0d weight_beats=%0d '
            'layer1_beats=%0d layer2_beats=%0d",'
        )
        instrumentation = instrumentation.replace(
            "__TVSIM_ORACLE_DISPLAY__", display_statement
        )
        if testbench_text.count(instrumentation_anchor) != 1:
            raise RuntimeError("expected one cycle-counter anchor in the public testbench")
        testbench.write_text(
            testbench_text.replace(
                instrumentation_anchor, instrumentation + instrumentation_anchor
            ),
            encoding="utf-8",
        )

        source_names = [
            "tb/edgedrnn_tb.sv",
            "tb/gen_input.sv",
            "tb/gen_weight.sv",
            "axis_fifo.sv",
            "bram_sdp.sv",
            "edgedrnn.sv",
            "hpc.sv",
            "hpe.sv",
            "ieu.sv",
            "mem_acc.sv",
            "mem_state.sv",
            "sigmoid_lut.sv",
            "tanh_lut.sv",
        ]
        obj_dir = temp_root / "obj_dir"
        compile_command = [
            "verilator",
            "--binary",
            "--timing",
            "-Wno-fatal",
            "-DSIM_DEBUG",
            "--top-module",
            "edgedrnn_tb",
            "--Mdir",
            str(obj_dir),
            f"-I{adapted_hdl}",
            *[str(adapted_hdl / name) for name in source_names],
        ]
        compile_result = _run_command(compile_command, cwd=temp_root)
        if compile_result.returncode:
            raise RuntimeError(f"Verilator compilation failed:\n{compile_result.stdout[-8000:]}")

        # The public testbench uses paths with six parent traversals. Running
        # from this depth preserves those paths without editing core RTL.
        runtime_cwd = temp_root
        for index in range(6):
            runtime_cwd /= f"run{index}"
        runtime_cwd.mkdir(parents=True)
        executable = obj_dir / "Vedgedrnn_tb"
        run_result = _run_command([str(executable)], cwd=runtime_cwd)
        output = run_result.stdout
        cycle_match = re.search(r"Elapsed Clock Cycles:\s*(\d+)", output)
        record_matches = re.findall(
            r"TVSIM_ORACLE timestep=(\d+) input_cycle=(\d+) "
            r"layer1_output_cycle=(\d+) output_cycle=(\d+) weight_beats=(\d+) "
            r"layer1_beats=(\d+) layer2_beats=(\d+)",
            output,
        )
        timestep_records = [
            {
                "timestep": int(timestep),
                "input_cycle": int(input_cycle),
                "layer1_output_cycle": int(layer1_output_cycle),
                "output_cycle": int(output_cycle),
                "latency_cycles": int(output_cycle) - int(input_cycle),
                "weight_beats": int(weight_beats),
                "layer1_weight_beats": int(layer1_beats),
                "layer2_weight_beats": int(layer2_beats),
            }
            for (
                timestep,
                input_cycle,
                layer1_output_cycle,
                output_cycle,
                weight_beats,
                layer1_beats,
                layer2_beats,
            ) in record_matches
        ]
        passed = "Testbench Passed" in output and cycle_match is not None
        if run_result.returncode or not passed:
            raise RuntimeError(f"EdgeDRNN RTL testbench failed:\n{output[-8000:]}")
        version_result = _run_command(["verilator", "--version"], cwd=temp_root)
        mismatch_count = output.count("Mismatch:")
        if len(timestep_records) != entry_counts["input"]:
            oracle_lines = [line for line in output.splitlines() if "TVSIM_ORACLE" in line]
            raise RuntimeError(
                "EdgeDRNN oracle record count mismatch: "
                f"expected {entry_counts['input']}, observed {len(timestep_records)}; "
                f"sample={oracle_lines[:3]}"
            )
        return {
            "status": "passed",
            "repository_commit": commit,
            "core_rtl_sha256": _tree_digest(repository, core_paths),
            "fixture_sha256": {key: _sha256(path) for key, path in data_paths.items()},
            "fixed_array_entries": entry_counts,
            "adapter_changes": [
                "gen_input testbench memory changed from dynamic to fixed unpacked array",
                "gen_weight testbench memory changed from dynamic to fixed unpacked array",
                "gold-output testbench memory changed from dynamic to fixed unpacked array",
                (
                    "gen_weight simulator-random tvalid changed to continuous valid "
                    "for the published peak-bandwidth contract"
                ),
                "edgedrnn_tb received non-intrusive input/output/weight-beat counters",
            ],
            "core_rtl_modified": False,
            "verilator_version": version_result.stdout.strip(),
            "elapsed_clock_cycles": int(cycle_match.group(1)),
            "functional_output_count": entry_counts["gold"],
            "timestep_record_count": len(timestep_records),
            "timestep_records": timestep_records,
            "mismatch_count": mismatch_count,
            "testbench_passed": (
                passed
                and mismatch_count == 0
                and len(timestep_records) == entry_counts["input"]
            ),
        }


def _validate_case(
    row: dict[str, Any],
    hardware: EdgeDRNNHardware,
    input_size: int,
) -> dict[str, Any]:
    equation_cycles = equation8_cycles(row, input_size, hardware.pe_count)
    equation_us = equation_cycles * hardware.cycle_ps / 1_000_000
    equation_us_float = _fraction_to_float(equation_us)
    equation_rounded_us = _round_one_decimal(equation_us)
    workload = EdgeDRNNWorkload.from_sparsity_percent(
        layers=int(row["layers"]),
        input_size=input_size,
        hidden_size=int(row["hidden_size"]),
        gamma_x_percent=row["gamma_dx_percent"],
        gamma_h_percent=row["gamma_dh_percent"],
    )
    event_result = run_edgedrnn_full_event(workload, hardware)
    event_us = float(event_result["mean_timestep_ps"]) / 1_000_000
    x_total = workload.x_columns_per_timestep
    h_total = workload.h_columns_per_timestep
    actual_gamma_x = 100.0 * (1.0 - workload.active_x_columns / x_total)
    actual_gamma_h = 100.0 * (1.0 - workload.active_h_columns / h_total)
    conservation_passed = _conservation_passed(event_result["conservation"])
    return {
        "network": row["network"],
        "published": {
            "mean_latency_us": row["latency_mean_us"],
            "estimated_latency_us": row["latency_estimated_us"],
            "gamma_dx_percent": row["gamma_dx_percent"],
            "gamma_dh_percent": row["gamma_dh_percent"],
        },
        "equation8_recalculation": {
            "cycles": _fraction_to_float(equation_cycles),
            "latency_us": equation_us_float,
            "latency_rounded_one_decimal_us": equation_rounded_us,
            "matches_published_rounded_estimate": (
                equation_rounded_us == float(row["latency_estimated_us"])
            ),
            "relative_error_vs_board_mean_percent": _relative_error_percent(
                equation_us_float, float(row["latency_mean_us"])
            ),
        },
        "full_event_representative_timestep": {
            "integerized_active_x_columns": workload.active_x_columns,
            "integerized_active_h_columns": workload.active_h_columns,
            "realized_gamma_dx_percent": actual_gamma_x,
            "realized_gamma_dh_percent": actual_gamma_h,
            "gamma_dx_quantization_error_points": actual_gamma_x
            - float(row["gamma_dx_percent"]),
            "gamma_dh_quantization_error_points": actual_gamma_h
            - float(row["gamma_dh_percent"]),
            "latency_us": event_us,
            "relative_error_vs_equation8_percent": _relative_error_percent(
                event_us, equation_us_float
            ),
            "relative_error_vs_board_mean_percent": _relative_error_percent(
                event_us, float(row["latency_mean_us"])
            ),
            "events": event_result["events"],
            "resources": event_result["resources"],
            "conservation": event_result["conservation"],
            "conservation_passed": conservation_passed,
            "kernel": event_result["kernel"],
        },
    }


def _replay_rtl_weight_trace(
    rtl_oracle: dict[str, Any], hardware: EdgeDRNNHardware
) -> dict[str, Any]:
    """Replay every RTL timestep from its observed physical weight-beat count."""

    records = rtl_oracle["timestep_records"]
    layers = 2
    input_size = 8
    hidden_size = 16
    column_bytes = 3 * hidden_size * hardware.weight_bytes_per_element
    beats_per_column = column_bytes // hardware.weight_beat_bytes
    if column_bytes % hardware.weight_beat_bytes:
        raise RuntimeError("RTL fixture column is not an integer number of weight beats")
    if any(record["weight_beats"] % beats_per_column for record in records):
        raise RuntimeError("RTL timestep contains a partial weight column")
    if any(
        record["weight_beats"]
        != record["layer1_weight_beats"] + record["layer2_weight_beats"]
        for record in records
    ):
        raise RuntimeError("per-layer RTL weight beats do not sum to the interface total")
    active_columns_by_layer = tuple(
        (
            record["layer1_weight_beats"] // beats_per_column,
            record["layer2_weight_beats"] // beats_per_column,
        )
        for record in records
    )
    workload = EdgeDRNNWorkload(
        layers=layers,
        input_size=input_size,
        hidden_size=hidden_size,
        active_x_columns=0,
        active_h_columns=0,
        timesteps=len(records),
        active_columns_by_layer_by_timestep=active_columns_by_layer,
        schedule_contract="rtl_fsm",
    )
    result = run_edgedrnn_full_event(workload, hardware)
    tvsim_cycles = [
        int(makespan_ps // hardware.cycle_ps)
        for makespan_ps in result["timestep_makespans_ps"]
    ]
    rtl_cycles = [int(record["latency_cycles"]) for record in records]
    relative_errors = [
        _relative_error_percent(tvsim_core, rtl)
        for tvsim_core, rtl in zip(tvsim_cycles, rtl_cycles, strict=True)
    ]
    rtl_window_cycles = records[-1]["output_cycle"] - records[0]["input_cycle"]
    tvsim_total_cycles = int(result["makespan_ps"] // hardware.cycle_ps)
    return {
        "contract": {
            "layers": layers,
            "input_size": input_size,
            "hidden_size": hidden_size,
            "timesteps": len(records),
            "beats_per_active_column": beats_per_column,
            "replay_input": (
                "per-timestep physical weight-beat counts observed at the RTL interface"
            ),
            "active_position_policy": (
                "per-layer counts are exact; x-versus-h positions within each layer "
                "are deterministic uniform placements because internal delta masks "
                "are not exported"
            ),
            "schedule_contract": (
                "rtl_fsm: activation=5*(H/K+1)+1 cycles per layer, "
                "inter-layer feedback=H/K+6 cycles, fixture input restart=9 cycles"
            ),
            "window_error_acceptance_percent": 1.0,
            "timestep_mape_acceptance_percent": 5.0,
            "timestep_max_error_acceptance_percent": 15.0,
        },
        "rtl": {
            "first_input_cycle": records[0]["input_cycle"],
            "last_output_cycle": records[-1]["output_cycle"],
            "window_cycles": rtl_window_cycles,
            "summed_timestep_latency_cycles": sum(rtl_cycles),
            "weight_beats": sum(record["weight_beats"] for record in records),
        },
        "tvsim_core": {
            "makespan_cycles": tvsim_total_cycles,
            "summed_timestep_latency_cycles": sum(tvsim_cycles),
            "weight_beats": result["events"]["weight_beats"],
            "conservation": result["conservation"],
        },
        "comparison": {
            "window_relative_error_percent": _relative_error_percent(
                tvsim_total_cycles, rtl_window_cycles
            ),
            "timestep_mape_percent": sum(abs(error) for error in relative_errors)
            / len(relative_errors),
            "timestep_max_abs_error_percent": max(abs(error) for error in relative_errors),
            "timestep_mean_signed_error_percent": sum(relative_errors)
            / len(relative_errors),
            "weight_beats_exact": (
                result["events"]["weight_beats"]
                == sum(record["weight_beats"] for record in records)
            ),
            "event_counts_conserved": _conservation_passed(result["conservation"]),
        },
        "per_timestep": [
            {
                "timestep": record["timestep"],
                "active_columns": sum(layer_counts),
                "active_columns_by_layer": list(layer_counts),
                "weight_beats": record["weight_beats"],
                "rtl_latency_cycles": rtl_latency,
                "tvsim_latency_cycles": tvsim_latency,
                "relative_error_percent": error,
            }
            for record, layer_counts, rtl_latency, tvsim_latency, error in zip(
                records,
                active_columns_by_layer,
                rtl_cycles,
                tvsim_cycles,
                relative_errors,
                strict=True,
            )
        ],
    }


def build_evidence(reference: dict[str, Any], rtl_repository: Path | None) -> dict[str, Any]:
    hardware_data = reference["hardware"]
    hardware = EdgeDRNNHardware(
        clock_hz=int(hardware_data["clock_hz"]),
        pe_count=int(hardware_data["pe_count"]),
        weight_port_bits=int(hardware_data["weight_hp_port_bits"]),
        weight_precision_bits=int(hardware_data["weight_precision_bits"]),
        activation_precision_bits=int(hardware_data["activation_precision_bits"]),
        weight_bandwidth_bytes_per_second=int(
            hardware_data["peak_weight_read_bandwidth_bytes_per_second"]
        ),
        delta_fifo_depth=int(hardware_data["delta_fifo_depth_entries"]),
        weight_fifo_depth=int(hardware_data["weight_fifo_depth_entries"]),
    )
    input_size = int(reference["workload_contract"]["input_size"])
    cases = [
        _validate_case(row, hardware, input_size)
        for row in reference["bare_metal_measurements"]
    ]

    largest_row = reference["bare_metal_measurements"][-1]
    sensitivity_workload = EdgeDRNNWorkload.from_sparsity_percent(
        layers=int(largest_row["layers"]),
        input_size=input_size,
        hidden_size=int(largest_row["hidden_size"]),
        gamma_x_percent=largest_row["gamma_dx_percent"],
        gamma_h_percent=largest_row["gamma_dh_percent"],
    )
    baseline = run_edgedrnn_full_event(sensitivity_workload, hardware)
    half_bandwidth = run_edgedrnn_full_event(
        sensitivity_workload,
        EdgeDRNNHardware(
            **{
                **hardware.__dict__,
                "weight_bandwidth_bytes_per_second": (
                    hardware.weight_bandwidth_bytes_per_second // 2
                ),
            }
        ),
    )
    half_pe = run_edgedrnn_full_event(
        sensitivity_workload,
        EdgeDRNNHardware(**{**hardware.__dict__, "pe_count": hardware.pe_count // 2}),
    )
    baseline_ps = float(baseline["makespan_ps"])
    sensitivity = {
        "network": largest_row["network"],
        "baseline_makespan_ps": int(baseline_ps),
        "half_weight_bandwidth": {
            "makespan_ps": half_bandwidth["makespan_ps"],
            "slowdown": half_bandwidth["makespan_ps"] / baseline_ps,
            "weight_bytes_exact": half_bandwidth["conservation"]["weight_bytes_exact"],
        },
        "half_pe_count": {
            "makespan_ps": half_pe["makespan_ps"],
            "slowdown": half_pe["makespan_ps"] / baseline_ps,
            "weight_bytes_exact": half_pe["conservation"]["weight_bytes_exact"],
            "mac_queue_stalls": half_pe["resources"]["mac_queue_stalls"],
        },
    }

    equation_errors = [
        abs(case["equation8_recalculation"]["relative_error_vs_board_mean_percent"])
        for case in cases
    ]
    event_errors = [
        abs(
            case["full_event_representative_timestep"][
                "relative_error_vs_board_mean_percent"
            ]
        )
        for case in cases
    ]
    checks = {
        "all_published_equation8_values_reproduced": all(
            case["equation8_recalculation"]["matches_published_rounded_estimate"]
            for case in cases
        ),
        "all_full_event_counts_conserved": all(
            case["full_event_representative_timestep"]["conservation_passed"]
            for case in cases
        ),
        "equation8_max_board_error_below_published_7_1_percent": max(equation_errors)
        < 7.1,
        "full_event_max_board_error_below_published_7_1_percent": max(event_errors)
        < 7.1,
        "half_bandwidth_slowdown_above_1_9": sensitivity["half_weight_bandwidth"][
            "slowdown"
        ]
        > 1.9,
        "half_pe_count_exposes_backpressure": sensitivity["half_pe_count"][
            "mac_queue_stalls"
        ]
        > 0,
    }
    rtl_oracle: dict[str, Any]
    if rtl_repository is None:
        rtl_oracle = {
            "status": "not_run",
            "reason": "Pass --rtl-repo at the audited EdgeDRNN commit to refresh RTL evidence."
        }
    else:
        rtl_oracle = run_rtl_oracle(rtl_repository)
        checks["rtl_testbench_passed"] = bool(rtl_oracle["testbench_passed"])
        rtl_replay = _replay_rtl_weight_trace(rtl_oracle, hardware)
        rtl_oracle["tvsim_weight_trace_replay"] = rtl_replay
        checks["rtl_timestep_records_complete"] = (
            rtl_oracle["timestep_record_count"]
            == rtl_oracle["fixed_array_entries"]["input"]
        )
        checks["rtl_weight_beats_replayed_exact"] = rtl_replay["comparison"][
            "weight_beats_exact"
        ] and rtl_replay["comparison"]["event_counts_conserved"]
        checks["rtl_replay_window_error_below_1_percent"] = abs(
            rtl_replay["comparison"]["window_relative_error_percent"]
        ) < rtl_replay["contract"]["window_error_acceptance_percent"]
        checks["rtl_replay_timestep_mape_below_5_percent"] = (
            rtl_replay["comparison"]["timestep_mape_percent"]
            < rtl_replay["contract"]["timestep_mape_acceptance_percent"]
        )
        checks["rtl_replay_timestep_max_error_below_15_percent"] = (
            rtl_replay["comparison"]["timestep_max_abs_error_percent"]
            < rtl_replay["contract"]["timestep_max_error_acceptance_percent"]
        )

    return {
        "schema": "tvsim.edgedrnn.system_validation",
        "reference": {
            "path": str(REFERENCE_PATH.relative_to(ROOT)),
            "sha256": _sha256(REFERENCE_PATH),
            "doi": reference["source"]["doi"],
            "repository_url": reference["source"]["repository_url"],
            "repository_commit": reference["source"]["repository_commit"],
        },
        "model_scope": {
            "simulated": [
                "one-element-per-cycle delta scanning",
                "finite delta FIFO",
                "one physical request per 64-bit DDR weight beat",
                "serialized weight-port bandwidth",
                "finite weight FIFO and MAC backpressure",
                "one MAC event per physical weight beat",
                "published 3H/K PE-array activation schedule"
            ],
            "not_parameterized_by_public_source": [
                "PS AXI-DMA setup and software polling latency",
                "PS classification_layer execution time",
                "DDR row/bank timing behind the reported sustained HP-port rate"
            ],
            "calibration_policy": (
                "No hidden latency constant is fitted to the six board measurements."
            ),
        },
        "cases": cases,
        "sensitivity": sensitivity,
        "rtl_oracle": rtl_oracle,
        "summary": {
            "equation8_mape_vs_board_percent": sum(equation_errors) / len(equation_errors),
            "equation8_max_abs_error_vs_board_percent": max(equation_errors),
            "full_event_mape_vs_board_percent": sum(event_errors) / len(event_errors),
            "full_event_max_abs_error_vs_board_percent": max(event_errors),
            "checks": checks,
            "passed": all(checks.values()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rtl-repo",
        type=Path,
        help="Path to an EdgeDRNN checkout at the frozen commit",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EVIDENCE_PATH,
        help="Evidence JSON destination",
    )
    args = parser.parse_args()
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    evidence = build_evidence(reference, args.rtl_repo)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence["summary"], indent=2))
    if not evidence["summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
