# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""python -m server --model-dir DIR [--backend cpu|npu --artifacts DIR] [--host 127.0.0.1 --port 8080]

DIR = a Hugging Face snapshot of docling-project/docling-layout-heron (tools/prepare_model.py downloads it).
--backend npu needs the artifacts of tools/make_artifacts.py and an XDNA1 NPU with pyxrt."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(prog="python -m server")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--backend", choices=("cpu", "npu"), default="cpu")
    ap.add_argument("--artifacts", help="NPU artifact directory (manifest.json, final.xclbin, ...); needed for --backend npu")
    ap.add_argument("--host", default="127.0.0.1", help="default: this machine only")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--threads", type=int, help="torch CPU threads")
    ap.add_argument("--threshold", type=float, default=0.6)
    a = ap.parse_args()
    import uvicorn
    from server.app import create_app
    from server.layout import HeronLayout
    bb = None
    if a.backend == "npu":
        if not a.artifacts:
            ap.error("--backend npu needs --artifacts")
        from runtime.npu_backbone import NpuBackbone
        bb = NpuBackbone(a.artifacts)
    uvicorn.run(create_app(HeronLayout(a.model_dir, bb, a.threads), a.threshold), host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
