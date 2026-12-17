# Contributing

Issues and pull requests are welcome. This project drives real hardware where a wrong design can
hang the NPU until a reboot, so the bar for engine changes is higher than for the server.

## Ground rules

- Read [docs/safety.md](docs/safety.md) and [docs/dma-rules.md](docs/dma-rules.md) before touching
  `design/` or `kernels/`.
- Say what you ran. A PR that changes a design should state the machine, driver, XRT and mlir-aie
  versions and the result of the CPU tests; a hardware result needs the command and the output.
- Keep numbers honest: measured values with date, machine and what was measured. No projected
  speedups in docs.
- No weights, xclbins, model files or test pages in git (see `.gitignore`).
- License: contributions are under Apache-2.0 (see LICENSE). Keep the SPDX line
  (`SPDX-License-Identifier: Apache-2.0`) in new source files. Files derived from mlir-aie keep
  Apache-2.0 WITH LLVM-exception and the AMD copyright line.

## Checks to run

```sh
python -m pytest -q tests                  # CPU only, no NPU: planner, simulator, reference, server
tools/scan.sh                              # private-name and secret scan, must print 0 hits
```

Engine changes also run in the toolchain container (`./build.sh`, see docs/toolchain.md).

## Bring-up method for a new op or design shape

The order matters; each step is cheap and catches a class of failures before the next one.

1. Write the op's CPU reference and add the layer form to the planner (`design/graph.py`). Test
   against random data (`tests/test_cpu.py`).
2. Run the design in the functional simulator (`tests/sim.py`, several seeds). It finds wrong
   strides, races and deadlocks without hardware. It does not model timing or BD limits.
3. Build the `_small` form (one column, a few tiles) and lint the instruction stream:
   `tools/insts_decode.py`, `tools/check_writebd.py`, `tools/check_d2wrap.py`.
4. Check kernel size and cycles statically (`tools/kasm.sh`, `kstatic.py`) before running.
5. First hardware run: the `_small` form, through `tools/npu_run.sh` (timeout, kernel-log check).
   If it hangs, stop, reboot, and bisect with the one-core probes ([docs/dma-rules.md](docs/dma-rules.md) section 4).
6. Compare against the reference: int8 must be bit-exact; bf16 within the tolerances in
   `design/graph.py` (`COS_MIN`, `TOL_LAYER`, `TOL_CHAIN`).
7. Only then the full shape and the timing table (`tools/layer_fit.py`, `tools/predict.py`).

## Where things go

- Engine (`design/`, `devices/`, `kernels/`, `runtime/xrt_runner.py`, `tests/sim.py`) is mirrored
  from the maintainer's working tree by `tools/sync-engine.sh`. Send engine PRs normally; the
  maintainer carries them back.
- Server, model prep and artifact packing (`server/`, `runtime/npu_backbone.py`, `tools/prepare_model.py`,
  `tools/make_artifacts.py`) live only here.
- Hardware facts (tile sizes, DMA channels) belong in `devices/npu1.py` and nowhere else. A new
  device is a new file there, not a branch in the designs.
