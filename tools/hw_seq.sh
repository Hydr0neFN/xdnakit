#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# hw_seq.sh OUTDIR test...: run tests one by one (run_tests.sh), never in parallel.
# Hang rule (Ph1g, docs/dma-rules.md 1b/6b): ANY non-zero exit, signal or timeout of a test = possible hang. The
# sequence stops at once, waits 90 s, runs the known-good `core` once. core not clean -> a HUNG line goes into the lock
# file and no further NPU run is allowed (tools/npu_run.sh refuses while the lock says HUNG). Never reset the device.
# Writes OUTDIR/seq.log (one SEQ line per test) and OUTDIR/seq.done. Exit 0 = all rc 0; 3 = stopped, core clean;
# 4 = HUNG (core not clean). NPU_LOCK: the lock file you hold.
cd "$(dirname "$0")/.."
: "${NPU_LOCK:?set NPU_LOCK}"; out=$1; shift; mkdir -p "$out"; hangs=0; L="$out/seq.log"; ret=0
for t in "$@"; do
  grep -q HUNG "$NPU_LOCK" 2>/dev/null && { echo "SEQ STOP lock says HUNG, $t not run" >> "$L"; ret=4; break; }
  rm -f "out/$t.json"                      # Ph1f: a failed test must not leave an older result to copy
  ./run_tests.sh "$t" >> "$L" 2>&1; rc=$?
  echo "SEQ $t rc=$rc $(date -Is)" >> "$L"; [ -e "out/$t.json" ] && cp "out/$t.json" "$out/$t.$(date +%s%N).json"
  if [ $rc != 0 ]; then
    hangs=1; echo "SEQ $t rc=$rc: possible hang, sequence stopped; wait 90 s, then core" >> "$L"; sleep 90
    ./run_tests.sh core >> "$L" 2>&1; rc2=$?; echo "SEQ core_after_hang rc=$rc2 $(date -Is)" >> "$L"
    if [ $rc2 = 0 ]; then echo "SEQ STOP after $t (core clean)" >> "$L"; ret=3
    else echo "HUNG after $t (core rc=$rc2) $(date -Is): no NPU run until reboot" >> "$NPU_LOCK"
         echo "SEQ STOP core not clean: HUNG" >> "$L"; ret=4; fi
    break
  fi
done
echo "SEQ END hangs=$hangs $(date -Is)" >> "$L"; touch "$out/seq.done"; exit $ret
