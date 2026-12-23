# Toolchain and build

Building the kernels and designs needs the AIE toolchain; running the finished xclbin needs only
XRT and `pyxrt`.

## What is pinned

| Part | Version |
|---|---|
| Base image | `debian:13-slim` at digest `sha256:8aa5a7bf5a19...` (Debian 13 trixie, Python 3.13) |
| XRT userland and `pyxrt` | 2.25.0-4~bpo13+1 (Debian trixie-backports: `libxrt-npu2`, `libxrt-utils-npu`, `python3-xrt`) |
| mlir-aie | 1.5.0 (wheel from the mlir-aie v1.5.0 GitHub release) |
| llvm-aie (Peano, the AIE2 C++ compiler) | 22.0.0.2026120415+f09f544d (the pin in mlir-aie v1.5.0 `utils/peano-requirements.txt`) |
| eudsl-python-extras | 0.1.0.20261101.540+19d4144 (the pin in mlir-aie v1.5.0 `python/requirements.txt`) |
| numpy, ml_dtypes, cloudpickle | 2.5.5, 0.7.0, 3.1.3 |
| Kernel driver (host) | `amdxdna` in Linux 7.0 |

The Python wheels are pinned by sha256 in `docker/requirements-toolchain.txt`. The llvm-aie wheel comes from
the `nightly` release of the llvm-aie repository: a moving tag. If that version is removed upstream, the
same file (same sha256) is still found in the [v0.1.0 release](https://github.com/Hydr0neFN/xdnakit/releases/tag/v0.1.0) of this
repository, which `docker/requirements-toolchain.txt` lists as a second source. To move to a newer compiler, take the
version from `utils/peano-requirements.txt` of a newer mlir-aie release and update the pins together.

The Debian XRT version is pinned too and can leave trixie-backports the same way. The five packages (`libxrt2`,
`libxrt-npu2`, `libxrt-utils`, `libxrt-utils-npu`, `python3-xrt`) are in the same release with a `SHA256SUMS` file: download
them, copy them into the image and replace the `apt-get install -t trixie-backports` step by `apt-get install ./*.deb`.
Debian keeps every version with its source at [snapshot.debian.org](https://snapshot.debian.org/package/xrt/).

`design/toolchain.py` switches the workarounds that differ between mlir-aie 1.3.4 (the first version
this engine was built on) and 1.5.0.

## Container

`docker/Dockerfile` builds the toolchain image from public parts only:

```sh
docker build --network host -t npucnn:pub -f docker/Dockerfile docker/     # about 2.3 GB, needs network; ./build.sh does it if the image is missing
```

The image holds the compiler and the Python API, not the NPU driver: the `amdxdna` kernel module and
`/dev/accel/accel0` come from the host, and `tools/dk.sh --npu` passes the device in. Building xclbins
and `insts.bin` needs no NPU. Licenses of what the build downloads are listed in [NOTICE](../NOTICE);
nothing from the image is redistributed by this repository.

Without Docker: install XRT 2.25 and the `amdxdna` driver on the host, create a Python 3.13 venv at
`/opt/mlir-aie/ironenv` (scripts use that path) and run
`pip install --require-hashes --no-deps -r docker/requirements-toolchain.txt`.

## Build

```sh
BUILD=build150 ./build.sh          # CPU tests, then every design -> build150/<design>/
BUILD=build150 tools/dk.sh python3 design/build.py bb640__dl_g0of1   # one design (the whole backbone in 1 run)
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

### Server in a container

If `pyxrt` is not importable by the host Python, run the server in the toolchain image plus the Python packages:

```sh
docker build --network host -t xdnakit:server -f docker/Dockerfile.server .
docker run --rm -p 127.0.0.1:8080:8080 --device /dev/accel/accel0 \
  --group-add "$(getent group render | cut -d: -f3)" --ulimit memlock=-1 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/w:ro" xdnakit:server python -m server --model-dir work/model --backend npu --artifacts work/artifacts --host 0.0.0.0
```

`--host 0.0.0.0` is the address inside the container; `-p 127.0.0.1:...` keeps the port local to the machine.

## CPU-only checks (no toolchain, no NPU)

```sh
python -m pytest -q tests
```
