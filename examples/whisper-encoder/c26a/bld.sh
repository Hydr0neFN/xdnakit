#!/bin/bash
# bld.sh NAME [--dry]: build F5_rb in npucnn:v150 with the patched 5-col aiecc (c20b), no NPU. Log c7/build/NAME.log
C7=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$C7/../../.." && pwd); mkdir -p $C7/build
nice -n 10 timeout 1800 docker run --rm --network none --memory 6g --memory-swap 6g --cpus 4 --user 1000:1000 \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e AIECC_PATH=/p/aiecc \
  -e LD_LIBRARY_PATH=/opt/mlir-aie/ironenv/lib/python3.13/site-packages/mlir_aie.libs \
  -e PATH=/c/c20b/bin:/opt/mlir-aie/ironenv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -v $ROOT:/w:ro -v "${C20W:?set C20W, see README}":/c:ro -v "${C20B:?set C20B, see README}"/mlir_aie_patched:/p:ro \
  -v $C7:/c7 -w /c7 npucnn:v150 python3 /c7/f5_build.py "$@" > $C7/build/$1.log 2>&1
echo rc=$? >> $C7/build/$1.log
