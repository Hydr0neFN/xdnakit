# HTTP API

OpenAI-style conventions (`/v1/...`, JSON, `{"error": {...}}`), local use. Default bind 127.0.0.1:8080.
No authentication, no TLS: do not expose it to a network.

Start: `python -m server --model-dir DIR [--backend cpu|npu] [--artifacts DIR] [--host H] [--port P] [--threads N] [--threshold 0.6]`.

## GET /health

`{"status": "ok"|"degraded", "layout": {"ready": true, "backend": "npu"|"cpu", "model": "docling-layout-heron"}, "ocr": {"ready": false, "reason": "..."}}`.
After an NPU hang `status` is `degraded`, `layout.ready` is false and `layout.error` says why.

## GET /v1/models

`{"object": "list", "data": [{"id": "docling-layout-heron", "object": "model", "created": ..., "owned_by": "docling-project", "capabilities": ["layout"], "backend": "npu"}]}`.
Only models that work are listed. OCR is not listed.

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

Always `501` `{"error": {"type": "not_implemented_error", "code": "ocr_not_implemented", "message": "..."}}`. Reserved
for the OCR work.

## Errors

| HTTP | code | cause |
|---|---|---|
| 400 | bad_json, bad_base64, bad_image, bad_threshold | malformed request; an image over 100 Mpixel or one that cannot be decoded is bad_image |
| 404 | model_not_found | `model` is not served |
| 413 | body_too_large | body over 32 MiB |
| 415 | bad_content_type | neither JSON nor `image/*` |
| 501 | ocr_not_implemented | `/v1/ocr` |
| 503 | layout_unavailable, npu_hang | no layout backend; the NPU hung (reboot needed) |

Error body: `{"error": {"message", "type", "code"}}`.

Requests are served one at a time (a lock around the NPU).

Example: [examples/layout_client.py](../examples/layout_client.py), [examples/layout.sh](../examples/layout.sh).
