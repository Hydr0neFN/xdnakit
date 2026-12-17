# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Hardware facts of XDNA1 (npu1, AIE2). Nothing else in this project may hold such a number."""
NAME = "npu1"
ARCH = "aie2"
COLS, CORE_ROWS = 4, 4                    # usable by the toolchain target; the chip has a fifth column
CORES = COLS * CORE_ROWS
ROW_SHIM, ROW_MEM, ROW_CORE0 = 0, 1, 2

L1_BYTES, L1_BANK_BYTES = 65536, 16384
L2_BYTES = 524288                         # per memory tile
PROGRAM_BYTES = 16384

H_CLOCK_MHZ = 1028                        # reported by the driver in the default power mode
PEAK_MAC_I8 = 256                         # int8 x int8 MAC per cycle and core
DMA_BYTES_PER_CYCLE = 4                   # one stream, one channel
INT8_L1_GOPS = 5100                       # measured: stock int8 GEMM, operands in L1, 16 cores (1 op = 1 mul or 1 add)
BF16_L1_GFLOPS = 1612                     # measured (Ph0 probe 6): stock bf16 GEMM 32x128x32, operands in L1, 16 cores
DDR_READ_GBS, DDR_WRITE_GBS = 23.2, 16.9  # measured: 4 columns, 2 channels each way
DDR_READ_1CH_GBS = DDR_WRITE_1CH_GBS = 15.5  # measured: 4 columns, 1 channel each way

MEM_BDS_PER_PARITY = 24                   # memory tile: even channels use BD 0-23, odd channels BD 24-47
MEM_DMA_DIMS, CORE_DMA_DIMS = 4, 3
MEM_LOCKS = 64
DMA_MAX_WRAP = 1023                       # largest explicit dimension size of a BD
LOCK_MAX = 63
HW_CONTEXTS = 6                           # per device
TIMER_LOW = 0x340F8                       # core tile register: free-running cycle counter
CORE_PROCESSOR_BUS = 0x32038              # core tile register, bit 0 = enable. A core that reads a tile register
                                          # (read_tm, e.g. TIMER_LOW) while it is 0 stalls for ever: the run hangs.

# Memory-tile DMA programmed from the runtime sequence (design/rt.py). Register offsets: aie-rt xaiemlgbl_params.h.
MEM_BD_BASE, MEM_BD_STRIDE = 0xA0000, 0x20      # 48 BDs of 8 words; word 1 holds the base address (19 bits, in words)
MEM_BD_ADDR_MASK = 0x7FFFF
MEM_DMA_OWN_BASE = 0x80000                # DMA address of a memory tile's own 512 KB (west 0, east 0x100000); the
                                          # static lowering adds it, the 1.3.4 runtime-task lowering does not (a hang)
MEM_QUEUE = {("S2MM", c): 0xA0604 + 8 * c for c in range(6)} | {("MM2S", c): 0xA0634 + 8 * c for c in range(6)}
MEM_LOCK_OWN_BASE = 64                    # a memory-tile BD names its own locks as 64 + id (0-63 west, 128-191 east)
MEM_TASK_DIMS = 3                         # address dims of a memory-tile BD written at run time, plus one iteration dim
MEM_BD_LEN_MAX_WORDS = (1 << 17) - 1
TASK_REPEAT_MAX = 255                     # start-queue repeat count (8 bits): a task runs at most 256 times
TASK_QUEUE_DEPTH = 4                      # tasks a DMA channel queue holds
SHIM_BDS = 16
ROW_SHIFT, COL_SHIFT = 20, 25             # tile address bits in a 32-bit register address
