# HTTP API

OpenAI-style conventions (`/v1/...`, JSON, `{"error": {...}}`), local use. Default bind 127.0.0.1:8080.
No authentication, no TLS: do not expose it to a network.

Start: `python -m server [--model-dir DIR] [--backend cpu|npu] [--artifacts DIR] [--ocr-dir DIR] [--ocr-artifacts DIR] [--host H] [--port P] [--threads N] [--threshold 0.6]`.
`--model-dir` starts `/v1/layout`, `--ocr-dir` starts `/v1/ocr`; give one or both. A route without its model answers 503.

## GET /health

`{"status": "ok"|"degraded", "layout": {"ready": true, "backend": "npu"|"cpu", "model": "docling-layout-heron"}, "ocr": {"ready": true, "backend": "npu"|"cpu", "model": "pp-ocrv6-small"}}`.
`ocr.backend` is where the recognition runs for big pages (the NPU, if `--ocr-artifacts` loaded); `ocr.ready` is false when no OCR model is loaded.
After an NPU hang `status` is `degraded`, `layout.ready` is false and `layout.error` says why; `ocr` stays ready with `backend` `cpu` and the same `error`.

## GET /v1/models

`{"object": "list", "data": [{"id": "docling-layout-heron", "object": "model", "created": ..., "owned_by": "docling-project", "capabilities": ["layout"], "backend": "npu"}]}`.
Only models that work are listed. The OCR model is `{"id": "pp-ocrv6-small", "capabilities": ["ocr"], "owned_by": "PaddlePaddle", ...}`.

## POST /v1/layout

Input, either:

- JSON `{"image": "<base64 or data: URL>", "model": "docling-layout-heron" (optional), "threshold": 0.6 (optional, 0 <= t < 1)}`
- a raw body with `Content-Type: image/png` (or any `image/*`); the threshold is then the server default.

Output:

```json
{"object": "layout", "model": "docling-layout-heron", "backend": "npu", "image": {"width": 1240, "height": 1754},
 "boxes": [{"label": "Table", "label_id": 8, "score": 0.97, "box": [x0, y0, x1, y1]}],
 "timings_ms": {"preprocess": 8.2, "model": 420.0, "npu": 116.0, "total": 430.0}}
```

`model` is the whole network (backbone + encoder + decoder); `npu` is the part spent in NPU runs (NPU backend only). The
numbers above are an example of the format, not a benchmark.

Boxes are pixel coordinates of the input image, `[x0, y0, x1, y1]`, as the model gives them (not
clipped to the page, so a value can be slightly negative or past the edge). Sorted by score, best first; only scores above the threshold are returned.

Classes (17, docling-layout-heron): Caption, Footnote, Formula, List-item, Page-footer, Page-header,
Picture, Section-header, Table, Text, Title, Document Index, Code, Checkbox-Selected,
Checkbox-Unselected, Form, Key-Value Region.

Post-processing is the Hugging Face `post_process_object_detection` for RT-DETR (sigmoid scores, top
300 queries, threshold, cxcywh to xyxy, scaled to the image), done in numpy.

## POST /v1/ocr

Input: the same two forms as `/v1/layout` (JSON `{"image": "<base64 or data: URL>", "model": "pp-ocrv6-small" (optional)}`, or a raw
`image/*` body). There are no other options.

Output:

```json
{"object": "ocr", "model": "pp-ocrv6-small", "backend": "npu", "image": {"width": 1240, "height": 1754},
 "lines": [{"box": [[x, y], [x, y], [x, y], [x, y]], "text": "Hello", "score": 0.98}],
 "timings_ms": {"det": 310.0, "rec": 420.0, "npu": 150.0, "total": 740.0}}
```

`backend` is where the recognition of this request ran: `npu`, or `cpu` (no NPU artifacts, a page too small to pay off on the NPU
(`MIN_Q` in `server/ocr.py`), a text line wider than the designs take, or after an NPU hang). Detection always runs on the CPU. `box` has the
4 corners of the text line (top-left, top-right, bottom-right, bottom-left) in pixels of the input image. `score` is the mean
probability of the characters. Lines come top to bottom, then left to right inside a row. Lines without any recognised text are dropped.
`timings_ms.npu` is the time in NPU runs (only when the NPU recognized).

Model: PP-OCRv6 small, detection + recognition, multi-language (the character table is stored in the recognition model). Pre- and
post-processing follow the RapidOCR 3.x defaults: the longest side is limited to 2000 px (`box` is mapped back to the input size), DB
post-processing with unclip ratio 1.6, lines are cropped to height 48 and recognized in batches of 6. There is no angle classifier
(text upside down is not read) and no padding of very flat images.

After an NPU hang (from layout or OCR) the server does not touch the NPU again: OCR goes on with the CPU recognizer, `/v1/layout`
answers 503 `npu_hang`. Reboot the machine ([safety.md](safety.md)).

## Errors

| HTTP | code | cause |
|---|---|---|
| 400 | bad_json, bad_base64, bad_image, bad_threshold (layout only) | malformed request; an image over 100 Mpixel or one that cannot be decoded is bad_image |
| 404 | model_not_found | `model` is not served |
| 413 | body_too_large | body over 32 MiB |
| 415 | bad_content_type | neither JSON nor `image/*` |
| 503 | layout_unavailable, ocr_unavailable, npu_hang | no layout or OCR model loaded; the NPU hung (layout only, reboot needed) |

Error body: `{"error": {"message", "type", "code"}}`.

Requests are served one at a time (a lock around the NPU), layout and OCR share the lock.

Examples: [examples/layout_client.py](../examples/layout_client.py), [examples/layout.sh](../examples/layout.sh), [examples/ocr.sh](../examples/ocr.sh).
