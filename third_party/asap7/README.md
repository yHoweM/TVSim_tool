# ASAP7 for TVSim_core

This directory integrates the predictive ASAP7 FinFET PDK and the 7.5-track
standard-cell library for arithmetic-unit area calibration. ASAP7 is not a
foundry TSMC N7 PDK and synthesis results are not signoff data.

## Pinned inputs

- PDK: https://github.com/The-OpenROAD-Project/asap7_pdk_r1p7
- Standard cells: https://github.com/The-OpenROAD-Project/asap7sc7p5t_28
- Device models: `pdk/models/hspice/7nm_{TT,FF,SS}.pm`
- Liberty views: `sc7p5t_28/LIB/NLDM/` (`.lib.7z`; requires `7z`)
- Synthesis adapter: `tvsim_core/area/asap7.py`
- Project-local Yosys: `.tools/yosys/bin/yosys`

Exact commits and tool versions are recorded in `manifest.json` and in every
synthesis result. The default characterization point is TT, RVT, 0.70 V.

## Reproduce the local installation

```bash
# GitHub mirror used by the current installation
git clone --depth 1 --filter=blob:none --sparse \
  https://ghfast.top/https://github.com/The-OpenROAD-Project/asap7_pdk_r1p7.git \
  third_party/asap7/pdk
git -C third_party/asap7/pdk sparse-checkout set models docs

git clone --depth 1 --filter=blob:none --sparse \
  https://ghfast.top/https://github.com/The-OpenROAD-Project/asap7sc7p5t_28.git \
  third_party/asap7/sc7p5t_28
git -C third_party/asap7/sc7p5t_28 sparse-checkout set LIB/NLDM

# Isolated toolchain and package cache inside the project
CONDA_PKGS_DIRS="$PWD/.tools/conda-pkgs" conda create --yes \
  --prefix "$PWD/.tools/yosys" --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge yosys
```

For STA, build OpenSTA and CUDD locally (system CMake/G++/Tcl/Flex/Bison/SWIG
and Eigen are used):

```bash
git clone --depth 1 --branch 3.0.0 \
  https://ghfast.top/https://github.com/cuddorg/cudd.git third_party/cudd
mkdir -p third_party/cudd/build && cd third_party/cudd/build
../configure --prefix="$PWD/../../.tools/cudd"
make -j2 && make install
cd ../../..
git clone --depth 1 https://ghfast.top/https://github.com/parallaxsw/OpenSTA.git \
  third_party/opensta
cmake -S third_party/opensta -B third_party/opensta/build \
  -DCMAKE_BUILD_TYPE=Release -DUSE_TCL_READLINE=OFF \
  -DCUDD_DIR="$PWD/third_party/.tools/cudd"
cmake --build third_party/opensta/build -j2
```

## Run the arithmetic smoke tests

```bash
python model_validation/runners/asap7_calibration/run_asap7_arithmetic_smoke.py
```

The runner merges the AO/INVBUF/OA/SIMPLE/SEQ Liberty cell groups, synthesizes
`add16`, `mul8`, and `mac8`, and writes logs, mapped netlists, cell counts, and
areas under `model_validation/evidence/asap7/arithmetic_smoke/`.

These probes validate the toolchain only. They are integer arithmetic, not
FP8/BF16 operators.

## FP8/BF16 arithmetic operators

```bash
python model_validation/runners/asap7_calibration/run_asap7_fp_operators.py
```

This runner verifies and synthesizes:
- `fp8_e4m3_mul_bf16`: E4M3FN inputs, exact BF16 product, one registered cycle;
- `bf16_add_comb`: combinational BF16 addition with RNE;
- `bf16_div_1cycle`: BF16 division with RNE and one registered cycle.

The reference model uses exact rational arithmetic. Validation exhaustively
covers all 65,536 FP8 input pairs and includes directed special-value/subnormal
cases plus deterministic random BF16 vectors. Results are written under
`model_validation/evidence/asap7/fp_operators/`. The same runner also invokes
`third_party/opensta/build/sta` for 500 MHz post-synthesis STA, reporting WNS,
TNS, and the worst path. Use `--skip-sta` for synthesis-only runs.

## D-side 64-input dot-product tree

```bash
python model_validation/runners/asap7_calibration/run_asap7_dtree.py
```

`bf16_dtree64` instantiates 64 registered FP8×FP8→BF16 multipliers and 63 BF16
adders in six registered reduction levels. The complete tree has seven-cycle
latency and II=1; 264 directed/random vectors are streamed consecutively and
checked bit-exactly against the rational reference model. Every reduction add
rounds to BF16, so this is not an exact wide accumulator.

The hierarchical, timing-driven TT/RVT/0.70 V result includes all arithmetic,
reduction registers, valid pipeline and top-level wiring cells in the synthesized
RTL: **8678.467980 µm²/tree**, with **+0.716176 ns** worst slack at 500 MHz.
Evidence is in `model_validation/evidence/asap7/dtree64/dtree64_results.json`.
This supersedes unit-only tree estimates that omitted the reduction registers.

## Vector lane and shared SFU

```bash
python model_validation/runners/asap7_calibration/run_asap7_vector_sfu.py
```

The vector probe implements 128 BF16 elements per 2048-bit lane, two operand
registers, two-cycle II=1 add/mul/max/MAC, exact FP8-to-BF16 conversion, and a
separately registered seven-level reduction tree. The second elementwise stage
cuts the MAC multiply-plus-add critical path; eight consecutive dependent MACs
are checked at II=1. MAC uses two BF16 roundings rather than claiming a
single-rounding fused FMA. The full 128-element design is synthesized with
hierarchy preserved to avoid flattening the repeated operators.

The SFU probes implement three/four/five-stage, II=1 exp/recip/rsqrt through
shared LUT-plus-interpolation hardware. Exp uses 256 entries over [-32,31.75]
with endpoint clamping; recip/rsqrt use mantissa LUTs with exponent scaling.
The five-stage version uses the timing-driven `abc_speed.script` mapping with a
2000 ps target. The runner checks cycle-by-cycle outputs against the
algorithmic model and reports approximation error. These are architecture/PPA
probes, not model-accuracy validation.

Current TT/RVT/0.70 V results, recorded in
`model_validation/evidence/asap7/vector_sfu/vector_sfu_results.json`:

| Probe | Area (µm²) | 500 MHz worst slack (ns) | Status |
|---|---:|---:|---|
| Full 128-element vector lane | 61728.585300 | +0.569007 | PASS |
| Three-stage SFU | 287.051040 | −0.452752 | FAIL |
| Four-stage SFU | 322.130520 | −0.374228 | FAIL |
| Five-stage SFU, timing-driven mapping | 415.180080 | +0.647914 | PASS |

All results include standard-cell area and post-synthesis STA with ideal wires,
but do not include placement/routing parasitics, clock-tree, top-level wiring,
or power signoff. A registered operator is not thereby proven to close 500 MHz;
only the rows marked PASS meet the current post-synthesis constraint. SRAM
remains a separate FinCACTI/CACTI or macro-calibration path.

When using ASAP7 in publications, cite the PDK and library references listed by
the upstream project, including DOI `10.1016/j.mejo.2016.04.006` and
`10.1109/ICCAD.2017.8203889`.
