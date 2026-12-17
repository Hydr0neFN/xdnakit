#!/bin/bash
# dk.sh [--npu] <cmd...>: run <cmd> in the toolchain container with the project mounted at /w.
# Container image: ${IMG:-npucnn:pub}: mlir-aie 1.5.0, Peano, pyxrt, numpy; build it with docker/Dockerfile (docs/toolchain.md).
# BUILD (build dir, default build) and NPUCNN_WA (design/toolchain.py) pass into the container. Ph2a: DKX = extra docker
# arguments (read-only mounts of the model and the test pages), OMP = OMP_NUM_THREADS.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEV=()
if [ "$1" = "--npu" ]; then shift; DEV=(--device /dev/accel/accel0 --group-add "$(getent group render | cut -d: -f3)" --ulimit memlock=-1); fi
exec nice -n "${NICE:-5}" docker run --rm --network none "${DEV[@]}" --memory "${CAP:-6g}" --memory-swap "${CAP:-6g}" --cpus 4 \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e BUILD="${BUILD:-build}" ${NPUCNN_WA:+-e NPUCNN_WA=$NPUCNN_WA} ${OMP:+-e OMP_NUM_THREADS=$OMP} ${DKX} -v "$ROOT:/w" -w /w "${IMG:-npucnn:pub}" "$@"
