# Changelog

## v0.2.0

- `tools/run_graph.py`: build and run your own small CNN from a layer list and an `.npz` of weights, checked against a CPU reference. Page and worked PyTorch example: [docs/custom-graph.md](docs/custom-graph.md).
- `tools/doctor.py`: read-only check of the machine, with a fix for each failed line.
- Quick start rewritten around the containers, with a verify step and expected output.
- `design/build.py`: full error text, the list of valid names after an unknown one, `--dry`.
- CI without an NPU: unit tests and every `graphs/*.json`.
- OCR: `POST /v1/ocr` with PP-OCRv6 small, recognition on the NPU; `tools/build_ocr.py` builds its artifacts.
- Examples: the Whisper-large encoder and Qwen3-Embedding-0.6B. The `c24a` to `c26a` lab scripts and the `k2dq` kernels are experimental; `k2dq` does not work on hardware.
- `docs/img/check_docs.py` reads its forbidden strings from the git-ignored `.scan-names`.

## v0.1.0 (2026-12-17)

First release: CNN inference engine and local layout-detection server.
