# SPDX-License-Identifier: Apache-2.0
"""python -m server [--model-dir DIR] [--backend cpu|npu --artifacts DIR] [--ocr-dir DIR [--ocr-artifacts DIR]] [--host 127.0.0.1 --port 8080]

--model-dir: a Hugging Face snapshot of docling-project/docling-layout-heron (tools/prepare_model.py downloads it); starts /v1/layout.
--backend npu needs the artifacts of tools/make_artifacts.py and an XDNA1 NPU with pyxrt.
--ocr-dir: the PP-OCRv6 small det + rec onnx files (tools/prepare_ocr.py downloads them); starts /v1/ocr. Detection runs on the CPU.
--ocr-artifacts: the NPU recognition artifacts of tools/build_ocr.py. Without them (or when the directory is missing)
recognition runs on the CPU."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(prog="python -m server")
    ap.add_argument("--model-dir", help="layout model; without it /v1/layout answers 503")
    ap.add_argument("--backend", choices=("cpu", "npu"), default="cpu")
    ap.add_argument("--artifacts", help="NPU artifact directory (manifest.json, final.xclbin, ...); needed for --backend npu")
    ap.add_argument("--ocr-dir", help="OCR models (det + rec onnx); without it /v1/ocr answers 503")
    ap.add_argument("--ocr-artifacts", help="NPU artifact directory of the OCR recognizer (tools/build_ocr.py)")
    ap.add_argument("--host", default="127.0.0.1", help="default: this machine only")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--threads", type=int, help="CPU threads (torch for layout, onnxruntime for OCR)")
    ap.add_argument("--threshold", type=float, default=0.6)
    a = ap.parse_args()
    if not (a.model_dir or a.ocr_dir):
        ap.error("give --model-dir (layout) and/or --ocr-dir (OCR)")
    if (a.backend == "npu" or a.artifacts) and not a.model_dir:
        ap.error("--backend npu and --artifacts belong to --model-dir (layout); OCR uses --ocr-artifacts")
    import uvicorn
    from server.app import create_app
    layout = ocr = None
    if a.model_dir:
        from server.layout import HeronLayout
        bb = None
        if a.backend == "npu":
            if not a.artifacts:
                ap.error("--backend npu needs --artifacts")
            from runtime.npu_backbone import NpuBackbone
            bb = NpuBackbone(a.artifacts)
        layout = HeronLayout(a.model_dir, bb, a.threads)
    if a.ocr_dir:
        from server.ocr import PpOcr
        npu = None
        if a.ocr_artifacts and os.path.isdir(a.ocr_artifacts):
            from runtime.npu_ocr import NpuOcr
            npu = NpuOcr(a.ocr_artifacts, a.threads)
        elif a.ocr_artifacts:
            print(f"server: {a.ocr_artifacts} does not exist: OCR recognition runs on the CPU", file=sys.stderr)
        ocr = PpOcr(a.ocr_dir, npu, a.threads)
    uvicorn.run(create_app(layout, a.threshold, ocr), host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
