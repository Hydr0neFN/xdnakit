#!/bin/bash
# build.sh [design ...]: CPU tests, then kernel + xclbin + insts for every design (default all) into build/<design>/.
# Runs in the toolchain container (tools/dk.sh, image ${IMG:-npucnn:pub}, built from docker/Dockerfile if missing). Exit 0 = all built.
# BUILD=build150 ./build.sh puts the output into build150/ (design/toolchain.py switches the workarounds by mlir-aie version).
set -e
cd "$(dirname "$0")"
IMG=${IMG:-npucnn:pub}; export IMG
if [ "$IMG" = npucnn:pub ] && ! docker image inspect "$IMG" >/dev/null 2>&1; then
  echo "build.sh: building $IMG from docker/Dockerfile (needs network, about 5 min)"
  nice -n 10 docker build --network host -t "$IMG" -f docker/Dockerfile docker/
fi
tools/dk.sh python3 tests/run_cpu.py
tools/dk.sh python3 design/build.py "$@"
tools/dk.sh env SRC=tools/k2static.cc tools/kasm.sh >/dev/null && tools/dk.sh python3 tools/kstatic.py ${BUILD:-build}/k.s > ${BUILD:-build}/kstatic.json
echo "build.sh: ok"
