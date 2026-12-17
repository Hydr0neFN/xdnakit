#!/bin/bash
# elf_tm.sh <build dir...>: count tile-register reads (lda.tm) in every core ELF of each design. 0 = no timer access.
cd "$(dirname "$0")/.."
OD=/opt/mlir-aie/ironenv/lib/python3.13/site-packages/llvm-aie/bin/llvm-objdump
for b in "$@"; do
  for e in "$b"/work/*core_*.elf; do
    echo "$e lda.tm=$(tools/dk.sh "$OD" -d "$e" | grep -c 'lda\.tm')"
  done
done
