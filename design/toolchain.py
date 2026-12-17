# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Toolchain version switch. Each workaround for an mlir-aie bug is on only for the versions that have the bug
(docs/upstream-issues.md). NPUCNN_WA=1 forces every workaround on, NPUCNN_WA=0 forces them off (A/B tests)."""
import importlib.metadata as _md
import os


def _version():
    try: v = _md.version("mlir_aie")
    except _md.PackageNotFoundError: return (0, 0, 0)          # CPU-only checks outside the toolchain container
    return tuple(int(x) for x in v.split("+")[0].split(".")[:3])


MLIR_AIE = _version()
_force = os.environ.get("NPUCNN_WA")
# upstream-issues.md 1: before 1.4.0 the npu.push_queue lowering kept 4 bits of the BD id, so an odd memory-tile channel
# (BD 24-47) started BD id - 16 (hangs, Ph1d). Workaround: write the start-queue register with npu.write32.
PUSH_QUEUE_DIRECT = MLIR_AIE < (1, 4, 0) if _force is None else _force == "1"
# upstream-issues.md 2: before 1.5.0 the runtime-task lowering (aiex.dma_configure_task) left out the memory tile's own
# base 0x80000 on npu1. Workaround: npu.writebd + maskwrite32 of the base, and the queue write (design/rt.py emit_bds).
# From 1.5.0 the engine emits dma_configure_task / dma_start_task (identical register writes: tools/insts_decode.py --set).
MEM_TASKS = MLIR_AIE >= (1, 5, 0) if _force is None else _force == "0"


def _lock_value_is_operand():
    """mlir-aie 1.5.0 (not in 1.3.4; versions between not checked): aie.use_lock and aiex.set_lock take the lock value
    as an i32 SSA operand (an arith.constant), not as an integer literal."""
    try:
        import inspect
        from aie.dialects._aie_ops_gen import UseLockOp
    except Exception:  # noqa: BLE001 (no toolchain: CPU-only checks)
        return MLIR_AIE >= (1, 5, 0)
    return "Value" in str(inspect.signature(UseLockOp.__init__).parameters["value"].annotation)


LOCK_VALUE_SSA = _lock_value_is_operand()
_n = [0]


def lock_value(v):
    """(lines to emit first, operand text) for a lock value: a literal, or an arith.constant on >= 1.5.0."""
    if not LOCK_VALUE_SSA: return [], str(v)
    _n[0] += 1; c = f"%lv{_n[0]}"
    return [f"{c} = arith.constant {v} : i32"], c


def _dma_bd_keyword_form():
    """mlir-aie 1.5.0: aie.dma_bd(%buf : type offset = O len = L sizes = [..] strides = [..]) (outermost first);
    1.3.4: aie.dma_bd(%buf : type, O, L, [<size = n, stride = s>, ...])."""
    try:
        from aie.dialects._aie_ops_gen import DMABDOp
    except Exception:  # noqa: BLE001
        return MLIR_AIE >= (1, 5, 0)
    return hasattr(DMABDOp, "static_offset")


DMA_BD_KEYWORDS = _dma_bd_keyword_form()


def dma_bd(buf, ty, off, length, dims):
    """aie.dma_bd text. dims: [(size, stride)] outermost first, in elements."""
    if DMA_BD_KEYWORDS:
        dm = f" sizes = [{', '.join(str(n) for n, _ in dims)}] strides = [{', '.join(str(s) for _, s in dims)}]" if dims else ""
        return f"aie.dma_bd(%{buf} : {ty} offset = {off} len = {length}{dm})"
    dm = ", [" + ", ".join(f"<size = {n}, stride = {s}>" for n, s in dims) + "]" if dims else ""
    return f"aie.dma_bd(%{buf} : {ty}, {off}, {length}{dm})"


def _npu_ops_ssa():
    """mlir-aie 1.5.0: npu.write32 / npu.maskwrite32 take address, value, mask and npu.push_queue takes bd_id and repeat
    as i32 SSA operands; 1.3.4 takes attributes."""
    try:
        import inspect
        from aie.dialects._aiex_ops_gen import NpuWrite32Op
    except Exception:  # noqa: BLE001
        return MLIR_AIE >= (1, 5, 0)
    return "Value" in str(inspect.signature(NpuWrite32Op.__init__).parameters["address"].annotation)


NPU_OPS_SSA = _npu_ops_ssa()


def _i32(v): return v - (1 << 32) if v >= 1 << 31 else v


def _consts(*vs):
    pre, ops = [], []
    for v in vs:
        _n[0] += 1; c = f"%nv{_n[0]}"; pre.append(f"{c} = arith.constant {_i32(v)} : i32"); ops.append(c)
    return pre, ops


def write32(adr, v):
    if not NPU_OPS_SSA: return [f"aiex.npu.write32 {{address = {adr} : ui32, value = {v} : ui32}}"]
    pre, (a, b) = _consts(adr, v)
    return pre + [f"aiex.npu.write32({a}, {b}) : i32, i32"]


def maskwrite32(adr, v, mask, col=None, row=None):
    at = f"column = {col} : i32, row = {row} : i32" if col is not None else ""
    if not NPU_OPS_SSA:
        return [f"aiex.npu.maskwrite32 {{address = {adr:#x} : ui32, {at + ', ' if at else ''}value = {v:#x} : ui32, mask = {mask:#x} : ui32}}"]
    pre, (a, b, m) = _consts(adr, v, mask)
    return pre + [f"aiex.npu.maskwrite32({a}, {b}, {m}) {{{at}}} : i32, i32, i32" if at else f"aiex.npu.maskwrite32({a}, {b}, {m}) : i32, i32, i32"]


def push_queue(col, row, dr, ch, bd, rep):
    if not NPU_OPS_SSA:
        return [f"aiex.npu.push_queue({col}, {row}, {dr} : {ch}) {{bd_id = {bd} : i32, issue_token = false, repeat_count = {rep} : i32}}"]
    pre, (b, r) = _consts(bd, rep)
    return pre + [f"aiex.npu.push_queue({col}, {row}, {dr} : {ch}) bd_id {b} repeat {r} {{issue_token = false}} : i32, i32"]
