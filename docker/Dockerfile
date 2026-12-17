# Public toolchain image for the npucnn engine: builds the xclbin + insts from a clean machine.
#   docker build -t npucnn:pub -f docker/Dockerfile docker/
# Parts (all public, all pinned):
#   Debian 13 slim (digest) + XRT 2.25 userland and pyxrt from trixie-backports (versions pinned)
#   mlir-aie 1.5.0, llvm-aie (Peano) 22.0.0.2026120415+f09f544d, eudsl-python-extras, numpy, ml_dtypes, cloudpickle
#   (Python wheels pinned by sha256 in requirements-toolchain.txt).
# Building needs network; running the image (tools/dk.sh) does not. The NPU driver (amdxdna) is the host kernel module.
FROM debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
ARG XRT_VERSION=1:2.25.0-4~bpo13+1
RUN echo "deb http://deb.debian.org/debian trixie-backports main" > /etc/apt/sources.list.d/backports.list \
 && apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates python3 python3-venv \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends -t trixie-backports \
      libxrt-npu2=${XRT_VERSION} libxrt-utils-npu=${XRT_VERSION} python3-xrt=${XRT_VERSION} \
 && rm -rf /var/lib/apt/lists/*
COPY requirements-toolchain.txt /tmp/requirements-toolchain.txt
RUN python3 -m venv /opt/mlir-aie/ironenv \
 && /opt/mlir-aie/ironenv/bin/pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements-toolchain.txt \
 && rm /tmp/requirements-toolchain.txt
ENV VIRTUAL_ENV=/opt/mlir-aie/ironenv \
    PATH=/opt/mlir-aie/ironenv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONPATH=/usr/lib/python3/dist-packages \
    PEANO_INSTALL_DIR=/opt/mlir-aie/ironenv/lib/python3.13/site-packages/llvm-aie
RUN python3 -c "import aie.iron, pyxrt; from aie.utils.compile.utils import compile_mlir_module; print(\"toolchain ok\")" \
 && test -x "${PEANO_INSTALL_DIR}/bin/clang++"
LABEL npucnn.toolchain="mlir-aie 1.5.0, llvm-aie 22.0.0.2026120415+f09f544d, XRT 2.25.0"
CMD ["bash"]
