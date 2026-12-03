#!/usr/bin/env bash
# Build Timeloop's dependency chain into a workspace-local prefix.
# No sudo, no system directories. Everything lands in third_party/timeloop/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="$HERE/local"
SRC="$HERE/src-deps"
LOG="$HERE/build-logs"
JOBS="${JOBS:-64}"
mkdir -p "$PREFIX" "$SRC" "$LOG"

fetch() { # url... outfile
  local out="${@: -1}"
  for url in "${@:1:$#-1}"; do
    echo "[fetch] $url"
    if curl -fL --connect-timeout 20 --retry 2 -o "$out" "$url"; then return 0; fi
  done
  echo "[fetch] FAILED: $out" >&2; return 1
}

step() { echo; echo "===== $1 ====="; }

# ---------------------------------------------------------------- GMP 6.3.0
step "GMP 6.3.0"
if [ ! -f "$PREFIX/lib/libgmp.so" ]; then
  cd "$SRC"
  fetch https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz \
        https://ftp.gnu.org/gnu/gmp/gmp-6.3.0.tar.xz \
        https://mirrors.tuna.tsinghua.edu.cn/gnu/gmp/gmp-6.3.0.tar.xz \
        gmp-6.3.0.tar.xz
  tar xf gmp-6.3.0.tar.xz
  cd gmp-6.3.0
  ./configure --prefix="$PREFIX" --enable-cxx >"$LOG/gmp.log" 2>&1
  make -j"$JOBS" >>"$LOG/gmp.log" 2>&1
  make install >>"$LOG/gmp.log" 2>&1
else echo "already installed"; fi
export CPPFLAGS="-I$PREFIX/include"
export LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib"
export LD_LIBRARY_PATH="$PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---------------------------------------------------------------- NTL 11.5.1
step "NTL 11.5.1"
if [ ! -f "$PREFIX/lib/libntl.so" ]; then
  cd "$SRC"
  fetch https://libntl.org/ntl-11.5.1.tar.gz \
        https://www.shoup.net/ntl/ntl-11.5.1.tar.gz \
        ntl-11.5.1.tar.gz
  tar xf ntl-11.5.1.tar.gz
  cd ntl-11.5.1/src
  ./configure PREFIX="$PREFIX" NTL_GMP_LIP=on SHARED=on \
      GMP_PREFIX="$PREFIX" >"$LOG/ntl.log" 2>&1
  make -j"$JOBS" >>"$LOG/ntl.log" 2>&1
  make install >>"$LOG/ntl.log" 2>&1
else echo "already installed"; fi

# ------------------------------------------------------- barvinok 0.41.6
# Release tarball bundles isl and polylib (built automatically).
step "barvinok 0.41.6 (bundled isl + polylib)"
if [ ! -f "$PREFIX/lib/libbarvinok.so" ]; then
  cd "$SRC"
  fetch https://barvinok.sourceforge.io/barvinok-0.41.6.tar.gz \
        https://sourceforge.net/projects/barvinok/files/barvinok-0.41.6.tar.gz/download \
        barvinok-0.41.6.tar.gz
  tar xf barvinok-0.41.6.tar.gz
  cd barvinok-0.41.6
  ./configure --prefix="$PREFIX" --enable-shared-barvinok \
      --with-gmp-prefix="$PREFIX" --with-ntl-prefix="$PREFIX" \
      >"$LOG/barvinok.log" 2>&1
  make -j"$JOBS" >>"$LOG/barvinok.log" 2>&1
  make install >>"$LOG/barvinok.log" 2>&1
else echo "already installed"; fi

# ------------------------------------------------------- libconfig 1.7.3
step "libconfig 1.7.3"
if [ ! -f "$PREFIX/lib/libconfig++.so" ]; then
  cd "$SRC"
  fetch https://hyperrealm.github.io/libconfig/dist/libconfig-1.7.3.tar.gz \
        https://github.com/hyperrealm/libconfig/releases/download/v1.7.3/libconfig-1.7.3.tar.gz \
        libconfig-1.7.3.tar.gz
  tar xf libconfig-1.7.3.tar.gz
  cd libconfig-1.7.3
  ./configure --prefix="$PREFIX" >"$LOG/libconfig.log" 2>&1
  make -j"$JOBS" >>"$LOG/libconfig.log" 2>&1
  make install >>"$LOG/libconfig.log" 2>&1
else echo "already installed"; fi

# ------------------------------------------------------- yaml-cpp 0.8.0
step "yaml-cpp 0.8.0"
if [ ! -f "$PREFIX/lib/libyaml-cpp.so" ] && [ ! -f "$PREFIX/lib64/libyaml-cpp.so" ]; then
  cd "$SRC"
  fetch https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz \
        yaml-cpp-0.8.0.tar.gz
  tar xf yaml-cpp-0.8.0.tar.gz
  cd yaml-cpp-0.8.0
  cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DCMAKE_INSTALL_LIBDIR=lib \
      -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF \
      -DBUILD_SHARED_LIBS=ON >"$LOG/yamlcpp.log" 2>&1
  cmake --build build -j"$JOBS" >>"$LOG/yamlcpp.log" 2>&1
  cmake --install build >>"$LOG/yamlcpp.log" 2>&1
else echo "already installed"; fi

# ------------------------------------------------------- boost 1.83.0
step "boost 1.83.0 (iostreams, serialization, thread + deps)"
if [ ! -f "$PREFIX/lib/libboost_serialization.so" ]; then
  cd "$SRC"
  fetch https://mirrors.tuna.tsinghua.edu.cn/boost/release/1.83.0/source/boost_1_83_0.tar.gz \
        https://archives.boost.io/release/1.83.0/source/boost_1_83_0.tar.gz \
        boost_1_83_0.tar.gz
  tar xf boost_1_83_0.tar.gz
  cd boost_1_83_0
  ./bootstrap.sh --prefix="$PREFIX" \
      --with-libraries=iostreams,serialization,thread,filesystem,chrono,atomic,date_time,regex \
      >"$LOG/boost.log" 2>&1
  ./b2 -j"$JOBS" variant=release link=shared,static threading=multi \
      cxxstd=17 install >>"$LOG/boost.log" 2>&1
else echo "already installed"; fi

step "dependency build complete"
ls "$PREFIX/lib" | head -50
