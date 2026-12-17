#!/bin/bash
# run_tests.sh [test ...]: NPU tests in a safe order, stop at the first failure. Exit 0 = every value equal to the reference.
# Order: one core (kernel), data path probes (docs/dma-rules.md), each layer on one column, then each layer on 16 cores.
# The caller owns the NPU: no other NPU user, NPU_LOCK names the lock file. Exit 3 = hang: stop, do not reset the device.
cd "$(dirname "$0")"
: "${NPU_LOCK:=${LIST:+none}}"; : "${NPU_LOCK:?set NPU_LOCK to the lock file you hold}"; export NPU_LOCK
T=("$@"); [ ${#T[@]} = 0 ] && T=(core core_t3 core_t9 core_maxpool mt_pass core_r3 core_rtm_plain core_rtm_setlock core_rtm_iter core_rtm_setlock_iter core_rtm_split2 core_rtm_shim3 rt_3x3_small rt_3x3_small_x2 rt_reduce256_small rt_reduce_small rt_3x3_s2_small rt_chain2_small rt_expand_small rt_shortcut_small res3_block_small res3_down_small rt_cast_small rt_3x3_bf16_small rt_expand_bf16_small res3_block_bf16_small res3_down_bf16_small mix_block_small bbt160_small bis_ring_chain_even bis_chain_even bis_ring_even bis_even bis_split_even bis_ring_chain res3_3x3_small res3_1x1_reduce_small res3_1x1_expand_small res3_3x3_s2_small
                                 res3_3x3 res3_1x1_reduce res3_1x1_expand res3_3x3_s2
                                 rt_3x3 rt_reduce rt_3x3_s2 rt_expand rt_shortcut rt_chain2 res3_block res3_down
                                 rt_cast rt_3x3_bf16 rt_expand_bf16 res3_block_bf16 res3_down_bf16 mix_block bbt160 bbt320 bbt160h)
[ -z "$LIST" ] || { echo "${T[@]}"; exit 0; }          # LIST=1: print the default test list
B=${BUILD:-build}; export BUILD=$B
mkdir -p out logs
for t in "${T[@]}"; do
  [ -e "$B/$t/final.xclbin" ] || { echo "not built: $t (run build.sh; BUILD=$B)"; exit 1; }
  # Ph1e: hangs 5-7 of Ph1d were stale builds (made before the push_queue fix). Refuse a build older than its sources,
  # and check the instruction stream (shim tokens = waits, memory-tile queue BD parity) before it goes to the NPU.
  new=$(find design devices kernels graphs -newer "$B/$t/insts.bin" -type f \( -name '*.py' -o -name '*.json' -o -name '*.cc' -o -name '*.h' \) | head -3)
  [ -z "$new" ] || { echo "stale build: $t is older than $new (run build.sh $t)"; exit 1; }
  python3 tools/insts_tokens.py "$B/$t/insts.bin" || { echo "run_tests.sh: $t instruction stream check failed"; exit 1; }
  echo "== $t $(date -Is)"
  LIMIT=150 tools/npu_run.sh python3 tests/npu.py out "$t" > "logs/$t.log" 2>&1; rc=$?
  tail -c 1500 "logs/$t.log"; echo
  [ $rc = 0 ] || { echo "run_tests.sh: $t failed, exit $rc"; exit $rc; }
done
echo "run_tests.sh: ok"