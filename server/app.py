# SPDX-License-Identifier: Apache-2.0
"""FastAPI app. The backends are plain objects, so the tests use fakes and need no model and no NPU.

layout backend: .model_id, .name ("npu" | "cpu" | ...), .detect(PIL image, threshold) -> (boxes, timings_ms dict).
A backend may raise runtime.npu_backbone.Hang: the app then refuses all further layout requests (503) until restarted.

ocr backend (server/ocr.py PpOcr): .model_id, .name ("npu" | "cpu" | ...), .hang (None, or the text of an NPU hang the backend
saw), .recognize(PIL image, npu=bool) -> (lines, backend used, timings_ms dict). After any NPU hang the app passes npu=False:
OCR goes on with the CPU recognizer, layout stays off.
"""
import base64
import binascii
import io
import json
import threading
import time

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

MAX_BODY = 32 * 2 ** 20           # bytes
MAX_PIXELS = 100_000_000          # decoded pixels (decompression-bomb guard)


class ApiError(Exception):
    def __init__(self, status, code, message, type_="invalid_request_error"):
        self.status, self.code, self.message, self.type = status, code, message, type_


async def _body(request):
    n = 0
    chunks = []
    async for c in request.stream():
        n += len(c)
        if n > MAX_BODY:
            raise ApiError(413, "body_too_large", f"request body is larger than {MAX_BODY} bytes")
        chunks.append(c)
    return b"".join(chunks)


def _image(raw, ctype):
    """The request body -> (PIL image, request options). JSON {"image": base64 or data URL, ...} or the raw image bytes."""
    opts = {}
    if ctype.startswith("application/json"):
        try:
            j = json.loads(raw)
            data = j["image"]
            if not isinstance(data, str):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            raise ApiError(400, "bad_json", 'body must be JSON with a string field "image" (base64 or data URL)')
        opts = {k: j[k] for k in ("model", "threshold") if k in j}
        if data.startswith("data:"):
            data = data.partition(",")[2]
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise ApiError(400, "bad_base64", "image is not valid base64")
    elif not ctype.startswith("image/"):
        raise ApiError(415, "bad_content_type", "Content-Type must be application/json or image/*")
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        img = Image.open(io.BytesIO(raw))
        if img.width * img.height > MAX_PIXELS:       # Pillow itself only refuses above 2 x MAX_IMAGE_PIXELS
            raise Image.DecompressionBombError
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError, ValueError):
        raise ApiError(400, "bad_image", "image cannot be decoded (png, jpeg, webp, ...)")
    return img, opts


def create_app(layout=None, default_threshold=0.6, ocr=None):
    app = FastAPI(title="xdnakit", docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()                       # one NPU owner: requests are served one at a time
    state = {"hang": None, "started": int(time.time())}

    @app.exception_handler(ApiError)
    async def _api_error(_, e):
        return JSONResponse({"error": {"message": e.message, "type": e.type, "code": e.code}}, e.status)

    @app.get("/health")
    def health():
        if layout is None:
            lay = {"ready": False}
        else:
            lay = {"ready": state["hang"] is None, "backend": layout.name, "model": layout.model_id}
        if state["hang"]:
            lay["error"] = state["hang"]
        o = {"ready": False} if ocr is None else {"ready": True, "backend": "cpu" if state["hang"] else ocr.name, "model": ocr.model_id}
        if ocr is not None and state["hang"]:
            o["error"] = state["hang"]
        return {"status": "ok" if state["hang"] is None and (layout or ocr) else "degraded", "layout": lay, "ocr": o}

    @app.get("/v1/models")
    def models():
        data = [] if layout is None else [{"id": layout.model_id, "object": "model", "created": state["started"],
                                           "owned_by": "docling-project", "capabilities": ["layout"],
                                           "backend": layout.name}]
        if ocr is not None:
            data.append({"id": ocr.model_id, "object": "model", "created": state["started"], "owned_by": "PaddlePaddle",
                         "capabilities": ["ocr"], "backend": "cpu" if state["hang"] else ocr.name})
        return {"object": "list", "data": data}

    @app.post("/v1/layout")
    async def v1_layout(request: Request):
        if layout is None:
            raise ApiError(503, "layout_unavailable", "no layout model is loaded", "server_error")
        img, opts = _image(await _body(request), request.headers.get("content-type", "").lower())
        if opts.get("model", layout.model_id) != layout.model_id:
            raise ApiError(404, "model_not_found", f"unknown model {opts['model']!r}; see /v1/models")
        thr = opts.get("threshold", default_threshold)
        if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not 0 <= thr < 1:
            raise ApiError(400, "bad_threshold", "threshold must be a number in [0, 1)")

        def run():
            with lock:
                if state["hang"]:
                    raise ApiError(503, "npu_hang", state["hang"], "server_error")
                try:
                    return layout.detect(img, float(thr))
                except RuntimeError as e:
                    if type(e).__name__ != "Hang":
                        raise
                    state["hang"] = f"{e}. The NPU is not used any more: reboot the machine, do not reset the device."
                    raise ApiError(503, "npu_hang", state["hang"], "server_error")
        boxes, timings = await run_in_threadpool(run)
        return {"object": "layout", "model": layout.model_id, "backend": layout.name,
                "image": {"width": img.width, "height": img.height}, "boxes": boxes,
                "timings_ms": {k: round(v, 1) for k, v in timings.items()}}

    @app.post("/v1/ocr")
    async def v1_ocr(request: Request):
        if ocr is None:
            raise ApiError(503, "ocr_unavailable", "no OCR model is loaded", "server_error")
        img, opts = _image(await _body(request), request.headers.get("content-type", "").lower())
        if opts.get("model", ocr.model_id) != ocr.model_id:
            raise ApiError(404, "model_not_found", f"unknown model {opts['model']!r}; see /v1/models")

        def run():
            with lock:
                res = ocr.recognize(img, npu=state["hang"] is None)
                if ocr.hang and not state["hang"]:           # the NPU hung under this request: it was answered by the CPU recognizer
                    state["hang"] = f"{ocr.hang}. The NPU is not used any more: reboot the machine, do not reset the device."
                return res
        lines, backend, timings = await run_in_threadpool(run)
        return {"object": "ocr", "model": ocr.model_id, "backend": backend, "image": {"width": img.width, "height": img.height},
                "lines": lines, "timings_ms": {k: round(v, 1) for k, v in timings.items()}}

    return app
