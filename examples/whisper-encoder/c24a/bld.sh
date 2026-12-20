#!/bin/bash
# bld.sh NAME [--dry] [--wc1|--wc2]: build the c5 frontend design in npucnn:v150 (no NPU). Log c5/build/NAME.log
C5=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$C5/../../.." && pwd); mkdir -p $C5/build
nice -n 10 timeout 1500 docker run --rm --network none --memory 6g --memory-swap 6g --cpus 4 --user 1000:1000 \
  -v $ROOT:/w:ro -v "${C20W:?set C20W, see README}":/c:ro -v "${C3:?set C3, see README}":/c3:ro -v $C5:/c5 -w /c5 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 npucnn:v150 \
  python3 /c5/fe_build.py "$@" > $C5/build/$1.log 2>&1
echo rc=$? >> $C5/build/$1.log
