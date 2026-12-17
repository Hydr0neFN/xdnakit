#!/bin/bash
# build.sh [design ...]: CPU tests, then kernel + xclbin + insts for every design (default all) into build/<design>/.
# Runs in the toolchain container (tools/dk.sh, image ${IMG:-npucnn:p0}). Exit 0 = all built.
# mlir-aie 1.5.0: IMG=npucnn:v150 BUILD=build150 ./build.sh (design/toolchain.py switches the workarounds).
set -e
cd "$(dirname "$0")"
tools/dk.sh python3 tests/run_cpu.py
tools/dk.sh python3 design/build.py "$@"
tools/dk.sh env SRC=tools/k2static.cc tools/kasm.sh >/dev/null && tools/dk.sh python3 tools/kstatic.py ${BUILD:-build}/k.s > ${BUILD:-build}/kstatic.json
echo "build.sh: ok"
