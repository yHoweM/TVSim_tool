#!/usr/bin/env bash
# Build CACTI 7.0 with the TVSim 7nm extension and install the Accelergy
# estimation plug-ins (CACTI + table-based) into the designated conda env.
# Everything stays inside the workspace; no sudo.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PIP=/home/yunhao.ma/.conda/envs/turbodiffusion/bin/pip
CALIB="$ROOT/model_validation/cacti_calibration"
LOG="$HERE/build-logs"
mkdir -p "$LOG"
cd "$HERE"

# 1. Standalone CACTI 7.0 + 7nm tech extension (reproduces the calibration in
#    model_validation/cacti_calibration/README.md).
if [ ! -d cacti ]; then
  git clone --depth 1 https://github.com/HewlettPackard/cacti.git
fi
cp "$CALIB/tech_params/7nm.dat" cacti/tech_params/
patch -p0 -N -d cacti < "$CALIB/parameter.cc.7nm.patch" || true
( cd cacti && make -j64 ) >"$LOG/cacti.log" 2>&1

# 2. Accelergy plug-ins. accelergy-cacti-plug-in bundles its own CACTI as a
#    git submodule; build it WITH the same 7nm patch so the plug-in can price
#    7nm SRAM, then pip-install both plug-ins. --no-build-isolation is needed
#    because the table-based plug-in's setup.py imports yaml at build time.
for repo in accelergy-cacti-plug-in accelergy-table-based-plug-ins; do
  if [ ! -d "$repo" ]; then
    git clone --depth 1 "https://github.com/Accelergy-Project/$repo.git" \
      || git clone --depth 1 "https://gitclone.com/github.com/Accelergy-Project/$repo.git"
  fi
done
( cd accelergy-cacti-plug-in && git submodule update --init cacti )
cp "$CALIB/tech_params/7nm.dat" accelergy-cacti-plug-in/cacti/tech_params/
patch -p0 -N -d accelergy-cacti-plug-in/cacti < "$CALIB/parameter.cc.7nm.patch" || true
# NB: invoke the inner make directly — a stale ./build directory shadows the
# plug-in Makefile's (non-PHONY) "build" target.
( cd accelergy-cacti-plug-in/cacti && make clean >/dev/null && make -j64 ) \
  >>"$LOG/cacti.log" 2>&1
chmod 775 accelergy-cacti-plug-in/cacti/cacti
"$PIP" install --no-build-isolation \
  ./accelergy-cacti-plug-in ./accelergy-table-based-plug-ins \
  >"$LOG/accelergy_plugins.log" 2>&1
echo "cacti + accelergy plug-ins done"
