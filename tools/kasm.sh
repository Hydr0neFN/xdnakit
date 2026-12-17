#!/bin/bash
# kasm.sh [defs...]: compile the kernel and write $BUILD/k.s (default build/k.s) (run inside the container).
set -e
SP=/opt/mlir-aie/ironenv/lib/python3.13/site-packages
B=${BUILD:-build}; mkdir -p $B
$SP/llvm-aie/bin/clang++ ${SRC:-kernels/aie2/conv_i8.cc} -o $B/k.s -S -I$SP/mlir_aie/include -std=c++20 \
  -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body -O2 -DNDEBUG -D__AIE_API_AIE_ADF_HPP__ \
  --target=aie2-none-unknown-elf "$@"
$SP/llvm-aie/bin/clang++ ${SRC:-kernels/aie2/conv_i8.cc} -o $B/k.o -c -I$SP/mlir_aie/include -std=c++20 \
  -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body -O2 -DNDEBUG -D__AIE_API_AIE_ADF_HPP__ \
  --target=aie2-none-unknown-elf "$@"
$SP/llvm-aie/bin/llvm-size $B/k.o
