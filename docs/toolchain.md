# Toolchain and build

Building the kernels and designs needs the AIE toolchain; running the finished xclbin needs only
XRT and `pyxrt`.

## What is pinned

| Part | Version |
|---|---|
| mlir-aie | 1.5.0 (`pip install mlir_aie==1.5.0`, from the mlir-aie GitHub release) |
| llvm-aie (Peano, the AIE2 C++ compiler) | 22.0.0.2026120415+f09f544d (the pin in mlir-aie v1.5.0 `utils/peano-requirements.txt`) |
| XRT | 2.25 (`pyxrt` for Python) |
| Kernel driver | `amdxdna` in Linux 7.0 |
| Python in the container | 3.13 |

`design/toolchain.py` switches the workarounds that differ between mlir-aie 1.3.4 (the first version
this engine was built on) and 1.5.0.

## Container

`docker/Dockerfile.v150` adds mlir-aie 1.5.0 and llvm-aie to a base image called `npucnn:p0`
(XRT 2.25, `pyxrt`, numpy, Python 3.13, mlir-aie's `ironenv` under `/opt/mlir-aie`).

Known gap: `npucnn:p0` is a local image derived from an earlier lab container; there is no public
Dockerfile for it yet, and building from a clean machine has not been tried. Until that exists, the
practical route is: install XRT 2.25 and the `amdxdna` driver on the host (or in your own image),
create a Python venv with `mlir_aie==1.5.0` and `llvm-aie` (the two pip lines in the Dockerfile),
and run the same commands as `tools/dk.sh` does, without the container.

## Build

```sh
IMG=npucnn:v150 BUILD=build150 ./build.sh          # CPU tests, then every design -> build150/<design>/
IMG=npucnn:v150 BUILD=build150 tools/dk.sh python3 design/build.py bb640__dl_g0of1   # one design (the whole backbone in 1 run)
```

`tools/dk.sh` runs a command in the container with the project mounted at `/w`, no network, a memory
cap (`CAP`, default 6g) and `nice`. `tools/dk.sh --npu` also passes `/dev/accel/accel0`.

The backbone design comes from the graph that `design/backbone.py` generates (shapes only: it needs no
model file; the weights are a separate input read at run time, `tools/prepare_model.py --convert`).
Then pack it:

```sh
tools/make_artifacts.py --build build150 --weights work/engine/bb640_weights.bin --out work/artifacts
```

`make_artifacts.py` writes `manifest.json`, `final.xclbin`, `insts_*.bin`, the weights and `SHA256SUMS`,
and checks the weight size against the planned graph. The manifest says which graph the xclbin was
built from; `NpuBackbone` asserts that the input tensor is what the host code packs (320x320, 64
channels, no halo: the stem im2col layout) and that the weight file has the size the manifest wants.

The xclbin and weights are build outputs and are not in git. An xclbin built by a different
toolchain build is a different file with the same behaviour, so checksums of xclbins are only
meaningful for one build.

## Running on hardware

Read [safety.md](safety.md) first. `tools/npu_run.sh CMD...` runs one command in the container with
a time limit and a before/after check of the kernel log (exit 3 = hang or driver error: stop and
reboot). The server runs on the host and needs `pyxrt` importable there.

## CPU-only checks (no toolchain, no NPU)

```sh
python -m pytest -q tests
```
