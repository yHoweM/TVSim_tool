#!/usr/bin/env bash
# Build Timeloop itself against the workspace-local dependency prefix.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="$HERE/local"
PY=/home/yunhao.ma/.conda/envs/turbodiffusion/bin/python
JOBS="${JOBS:-64}"

BOOST_PREFIX="$HERE/boost-conda"
export BOOSTDIR="$BOOST_PREFIX"
export LIBCONFIGPATH="$PREFIX"
export YAMLCPPPATH="$PREFIX"
export BARVINOKPATH="$PREFIX"
export NTLPATH="$PREFIX"
export CPATH="$PREFIX/include:$BOOST_PREFIX/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$PREFIX/lib:$BOOST_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$PREFIX/lib:$BOOST_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$HERE/timeloop"
if [ ! -e src/pat ]; then
  cp -r pat-public/src/pat src/pat
fi

"$PY" -m SCons -j"$JOBS" --with-isl 2>&1 | tee "$HERE/build-logs/timeloop.log"

mkdir -p "$HERE/bin"
for tool in timeloop-model timeloop-mapper timeloop-metrics; do
  cat > "$HERE/bin/$tool" <<EOF
#!/usr/bin/env bash
export LD_LIBRARY_PATH="$HERE/timeloop/build:$PREFIX/lib:$HERE/boost-conda/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "$HERE/timeloop/build/$tool" "\$@"
EOF
  chmod +x "$HERE/bin/$tool"
done
echo "wrappers -> $HERE/bin"
