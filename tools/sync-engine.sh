#!/bin/bash
# sync-engine.sh SRC: copy the engine from a working tree (SRC = the directory that holds design/, devices/, kernels/) into this repo.
# Maintainer tool: not needed to use or build the repo.
# Re-run after the working tree changed; then `git diff` shows exactly what moved. Never deletes: a file that is in
# the repo but no longer in SRC is reported as STALE (remove it by hand).
#
# COPIED (allowlist, below): design/*.py devices/*.py kernels/aie2/* runtime/xrt_runner.py graphs/*.json (not ocr_*)
#   tests/{test_cpu,sim,run_cpu,npu,diag_runs}.py  build.sh run_tests.sh  docs/{dma-rules,upstream-issues}.md
#   tools/: the build, check and bring-up helpers listed in TOOLS; ph3/mk_manifest.py is NOT copied (this repo has its
#   own tools/make_artifacts.py that takes explicit paths).
# LEFT OUT, on purpose:
#   docker/ (repo-owned: the public Dockerfile; the lab image npucnn:p0 is not published)
#   models/ build*/ out/ logs/ core.* trash_*/   model-derived files, build dirs, run logs, core dumps (never in git)
#   ph2c/ ph3/ ph*-report.md PROGRESS-*.md report.md   experiment logs, deploy drivers, per-phase notes
#   ocr/ (repo-owned: the OCR artifact build, tools/build_ocr.py) graphs/ocr_*.json   OCR lab work, not synced
#   tools/ph1f_*, ph1g_*, ph2a_*   lab drivers that stop other services and use lab paths
#   tests/{debug_core,simdbg,simprobe,simrt}.py   one-off debug scripts
set -eu
SRC=${1:?usage: sync-engine.sh SRC (the engine working tree)}
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$SRC/design" ] || { echo "sync-engine.sh: $SRC is not an engine tree"; exit 1; }
TOOLS="bb_page.py bb_runs.py bb_units.py check_d2wrap.py check_writebd.py core_fit.py dk.sh elf_tm.sh hw_seq.sh \
import_heron.py insts_decode.py insts_tokens.py k2static.cc kasm.sh kc.py kcycles.py kstatic.py layer_fit.py mk_weights.py \
npu_run.sh predict.py"
LIST=$(mktemp); TMP=$(mktemp); trap 'rm -f "$LIST" "$TMP"' EXIT
SPDX_SED="s/SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception/SPDX-License-Identifier: Apache-2.0/"
cd "$SRC"
{ ls design/*.py devices/*.py runtime/xrt_runner.py; ls graphs/*.json | grep -v '/ocr_'; ls kernels/aie2/*
  for t in test_cpu sim run_cpu npu diag_runs; do echo tests/$t.py; done
  echo build.sh; echo run_tests.sh; echo docs/dma-rules.md; echo docs/upstream-issues.md
  for t in $TOOLS; do echo tools/$t; done; } | sort > "$LIST"
n=0
while read -r f; do
  [ -f "$f" ] || { echo "MISSING in SRC: $f"; continue; }
  mkdir -p "$HERE/$(dirname "$f")"
  # License rewrite: the source tree still says "Apache-2.0 WITH LLVM-exception"; this repo is plain Apache-2.0 except the two
  # files derived from mlir-aie (LICENSES/LLVM-exception.txt). Compare and copy the rewritten form.
  case "$f" in kernels/aie2/conv_i8.cc|kernels/aie2/conv_bf16.h) cp "$f" "$TMP" ;; *) sed "$SPDX_SED" "$f" > "$TMP" ;; esac
  cmp -s "$TMP" "$HERE/$f" || { cp -p "$f" "$HERE/$f"; cp "$TMP" "$HERE/$f"; echo "updated $f"; }
  n=$((n+1))
done < "$LIST"
cd "$HERE"
# STALE check: engine-owned folders only (repo-owned files live elsewhere: server/, tests/test_server.py, ...)
for f in $(ls design/*.py devices/*.py kernels/aie2/* graphs/*.json 2>/dev/null); do
  grep -qx "$f" "$LIST" || echo "STALE (not in SRC): $f"
done
# License check: only the two mlir-aie-derived files may carry the LLVM exception.
bad=$(grep -rIl "WITH LLVM-exception" . --exclude-dir=.git --exclude-dir=LICENSES | grep -v "^./kernels/aie2/conv_i8.cc$\|^./kernels/aie2/conv_bf16.h$\|^./tools/sync-engine.sh$\|^./NOTICE$\|^./README.md$\|^./CONTRIBUTING.md$" || true)
[ -z "$bad" ] || { echo "sync-engine.sh: files with the LLVM exception that are not mlir-aie derived (fix their SPDX line by hand): $bad"; exit 1; }
# Scrub: the working tree names a private path once; keep the repo free of private names (tools/scan.sh checks).
sed -i 's#docker/Dockerfile.v150#docker/Dockerfile#' docs/upstream-issues.md
sed -i 's#Text and repro: out/.*#Text and repro: see the upstream issue (link added when it is filed).#' docs/upstream-issues.md
echo "sync-engine.sh: $n files from $SRC"
