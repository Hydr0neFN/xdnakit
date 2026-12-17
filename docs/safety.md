# Safety: a hung NPU design needs a reboot

What happened during development on the verified machine (Ryzen 5 7640U, amdxdna, XRT 2.25):

- A design with a missing DMA wait (or a bad lock/BD setup) does not fail: the run never finishes
  and the NPU stops answering. See [dma-rules.md](dma-rules.md) section 1.
- Resetting the PCI device (function level reset) after such a hang wedged the platform management
  firmware (SMU) and took the integrated GPU down with it. Only a reboot recovered. Do not reset the
  device, unbind/rebind the driver, or reload the `amdxdna` module to recover.
- After a hang that the driver did recover from, wait 90 s before the next run ([dma-rules.md](dma-rules.md)
  section 1b).

Rules for anyone running new designs:

1. Run the CPU simulator first (`tests/sim.py`, `tests/run_cpu.py`) and the instruction-stream lints
   (`tools/insts_decode.py`, `tools/check_writebd.py`, `tools/check_d2wrap.py`). They find wrong
   strides, races and missing waits before hardware does.
2. Every NPU run goes through `runtime/xrt_runner.py`, `runtime/npu_backbone.py` or `runtime/npu_ocr.py`, which use a
   timeout. A timeout raises `Hang`. After a `Hang`, stop; do not try another run until the machine
   is rebooted.
3. Only one process should hold the NPU. The device has 6 hardware contexts; other NPU users
   (speech models and the like) take them. Take your own lock around runs if several programs share
   the device.
4. Start with the `_small` form of a graph (one column, a few tiles) for any new design shape.
5. Do not change the NPU clock or SMU settings through unofficial tools while testing; a hang during
   such a change is the worst case.

The server follows rule 2: after a `Hang` it disables `/v1/layout` (503, "reboot the machine") and
does not fall back to the CPU by itself.
The OCR recognizer (`runtime/npu_ocr.py`) raises the same `Hang`. The server then marks the NPU as dead for layout and OCR: `/v1/layout`
answers 503, and `/v1/ocr` goes on with the CPU recognizer (the request that hung is answered by it too). Reboot the machine.
