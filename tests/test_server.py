# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Server tests with a fake layout backend: no model, no NPU, no torch."""
import base64
import io
import os
import sys

import pytest
from PIL import Image

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from fastapi.testclient import TestClient  # noqa: E402
from server.app import MAX_BODY, create_app  # noqa: E402


class Hang(RuntimeError):          # the app recognises the NPU hang by this class name (no pyxrt import needed)
    pass


class FakeLayout:
    model_id, name = "docling-layout-heron", "fake"

    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def detect(self, img, threshold):
        self.calls.append((img.size, threshold))
        if self.fail:
            raise self.fail
        return [{"label": "Text", "label_id": 9, "score": 0.9, "box": [1.0, 2.0, 30.0, 40.0]}], {"total": 1.25, "model": 1.0}


def png(w=40, h=30, mode="RGB"):
    b = io.BytesIO()
    Image.new(mode, (w, h), "white" if mode != "L" else 255).save(b, "PNG")
    return b.getvalue()


def b64(raw):
    return base64.b64encode(raw).decode()


@pytest.fixture
def lay():
    return FakeLayout()


@pytest.fixture
def client(lay):
    return TestClient(create_app(lay))


def err(r, status, code):
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code
    assert set(r.json()["error"]) == {"message", "type", "code"}


def test_health_and_models(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["layout"] == {"ready": True, "backend": "fake", "model": "docling-layout-heron"}
    assert h["ocr"]["ready"] is False
    m = client.get("/v1/models").json()
    assert m["object"] == "list" and [d["id"] for d in m["data"]] == ["docling-layout-heron"]
    assert m["data"][0]["object"] == "model"


def test_layout_json_base64_and_data_url(client, lay):
    for img in (b64(png()), "data:image/png;base64," + b64(png())):
        r = client.post("/v1/layout", json={"image": img})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["object"] == "layout" and j["model"] == "docling-layout-heron" and j["backend"] == "fake"
        assert j["image"] == {"width": 40, "height": 30}
        assert j["boxes"] == [{"label": "Text", "label_id": 9, "score": 0.9, "box": [1.0, 2.0, 30.0, 40.0]}]
        assert j["timings_ms"] == {"total": 1.2, "model": 1.0}
    assert lay.calls == [((40, 30), 0.6)] * 2


def test_layout_raw_body_and_threshold(client, lay):
    r = client.post("/v1/layout", content=png(8, 9), headers={"Content-Type": "image/png"})
    assert r.status_code == 200 and r.json()["image"] == {"width": 8, "height": 9}
    r = client.post("/v1/layout", json={"image": b64(png()), "threshold": 0.25, "model": "docling-layout-heron"})
    assert r.status_code == 200 and lay.calls[-1] == ((40, 30), 0.25)


def test_layout_other_modes_decode(client):
    assert client.post("/v1/layout", json={"image": b64(png(mode="L"))}).status_code == 200
    assert client.post("/v1/layout", json={"image": b64(png(mode="RGBA"))}).status_code == 200


@pytest.mark.parametrize("body,code", [
    ({"image": "not base64!"}, "bad_base64"),
    ({"image": b64(b"hello")}, "bad_image"),
    ({"image": 5}, "bad_json"),
    ({"pic": "x"}, "bad_json"),
    ({"image": b64(png()), "threshold": 1.5}, "bad_threshold"),
    ({"image": b64(png()), "threshold": "high"}, "bad_threshold"),
    ({"image": b64(png()), "threshold": True}, "bad_threshold"),
])
def test_layout_bad_requests(client, body, code):
    err(client.post("/v1/layout", json=body), 400, code)


def test_layout_unknown_model_wrong_type_and_garbage(client):
    err(client.post("/v1/layout", json={"image": b64(png()), "model": "gpt-4"}), 404, "model_not_found")
    err(client.post("/v1/layout", content=b"x", headers={"Content-Type": "text/plain"}), 415, "bad_content_type")
    err(client.post("/v1/layout", content=b"not json", headers={"Content-Type": "application/json"}), 400, "bad_json")
    err(client.post("/v1/layout", content=b"garbage", headers={"Content-Type": "image/png"}), 400, "bad_image")


def test_layout_body_too_large(client):
    err(client.post("/v1/layout", content=b"\0" * (MAX_BODY + 1), headers={"Content-Type": "image/png"}), 413, "body_too_large")


def test_layout_without_model_is_503():
    c = TestClient(create_app(None))
    err(c.post("/v1/layout", json={"image": b64(png())}), 503, "layout_unavailable")
    assert c.get("/health").json()["status"] == "degraded" and c.get("/v1/models").json()["data"] == []


def test_ocr_is_501(client):
    for kw in ({"json": {"image": b64(png())}}, {}):
        r = client.post("/v1/ocr", **kw)
        err(r, 501, "ocr_not_implemented")
        assert r.json()["error"]["type"] == "not_implemented_error"


def test_hang_disables_layout_until_restart():
    f = FakeLayout(fail=Hang("run state 3 after 10.00 s"))
    c = TestClient(create_app(f))
    r = c.post("/v1/layout", json={"image": b64(png())})
    err(r, 503, "npu_hang")
    assert "reboot" in r.json()["error"]["message"]
    f.fail = None
    err(c.post("/v1/layout", json={"image": b64(png())}), 503, "npu_hang")
    assert len(f.calls) == 1                           # the NPU is not touched again
    h = c.get("/health").json()
    assert h["status"] == "degraded" and h["layout"]["ready"] is False and "reboot" in h["layout"]["error"]


def test_other_backend_errors_are_not_a_hang(lay):
    lay.fail = ValueError("boom")
    c = TestClient(create_app(lay), raise_server_exceptions=False)
    assert c.post("/v1/layout", json={"image": b64(png())}).status_code == 500
    lay.fail = None
    assert c.post("/v1/layout", json={"image": b64(png())}).status_code == 200
