#!/bin/bash
# dkb.sh <cmd...>: run in npucnn:v150 with c20b patched aiecc (5-col npu1) + xclbinutil wrapper.
# Mounts: ph1a -> /w (ro), c20b -> /c (ro), c6 -> /c6 (rw).
C6=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$C6/../../.." && pwd)
exec nice -n 5 docker run --rm --network none --memory 8g --memory-swap 8g --cpus 4 \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -v $ROOT:/w:ro -v "${C20B:?set C20B, see README}":/c:ro -v $C6:/c6 \
  -e AIECC_PATH=/c/mlir_aie_patched/aiecc \
  -e LD_LIBRARY_PATH=/opt/mlir-aie/ironenv/lib/python3.13/site-packages/mlir_aie.libs \
  -e PATH=/c/bin:/opt/mlir-aie/ironenv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -w /c6 npucnn:v150 "$@"
