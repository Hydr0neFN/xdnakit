# SPDX-License-Identifier: Apache-2.0
"""OCR tests without the models and without the NPU: DB post-processing on synthetic probability maps, line crops, batching,
CTC decode, the group planner, and PpOcr with a fake detector and fake recognizers on a PIL text image.
tests/test_ocr.py::test_real_models also runs when OCR_MODEL_DIR points at the PP-OCRv6 small onnx files (tools/prepare_ocr.py)."""
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
cv2 = pytest.importorskip("cv2")
from runtime import npu_ocr  # noqa: E402
from server import ocr  # noqa: E402


def blobs(h, w, rects, p=0.9):
    m = np.zeros((1, 1, h, w), np.float32)
    for x0, y0, x1, y1 in rects:
        m[0, 0, y0:y1, x0:x1] = p
    return m


def test_det_boxes_grow_by_the_unclip_distance():
    (b, s), = ocr.det_boxes(blobs(160, 640, [(100, 60, 400, 100)]), 160, 640)        # 300 x 40 text line
    d = 300 * 40 * ocr.UNCLIP / (2 * (300 + 40))                                       # about 22.6 px on every side
    assert b.shape == (4, 2) and s == pytest.approx(0.9, abs=0.05)
    assert b[:, 0].min() == pytest.approx(100 - d, abs=3) and b[:, 0].max() == pytest.approx(399 + d, abs=3)
    assert b[:, 1].min() == pytest.approx(60 - d, abs=3) and b[:, 1].max() == pytest.approx(99 + d, abs=3)
    assert b[0][0] < b[1][0] and b[0][1] < b[3][1]                                     # order: top-left, top-right, bottom-right, bottom-left


def test_det_boxes_scale_to_the_source_size_and_drop_weak_and_tiny():
    pred = blobs(160, 640, [(100, 60, 400, 100), (500, 10, 520, 12), (10, 120, 200, 150)])
    pred[0, 0, 120:150, 10:200] = 0.4                                                  # above THRESH, below BOX_THRESH: dropped
    got = ocr.det_boxes(pred, 320, 1280)                                               # source twice as big
    assert len(got) == 1 and got[0][0][:, 0].max() > 799


def test_sort_boxes_by_line_then_x():
    def box(x, y): return np.array([[x, y], [x + 50, y], [x + 50, y + 20], [x, y + 20]], np.float32)
    items = [(box(300, 105), 1), (box(10, 200), 2), (box(10, 100), 3), (box(100, 100), 4)]
    assert [i[1] for i in ocr.sort_boxes(items)] == [3, 4, 1, 2]                       # 105 vs 100: the same line
    assert ocr.sort_boxes([]) == []


def test_crop_line_and_vertical_rotation():
    img = np.zeros((200, 300, 3), np.uint8); img[50:70, 40:240] = 255
    wide = ocr.crop_line(img, np.array([[40, 50], [240, 50], [240, 70], [40, 70]], np.float32))
    assert wide.shape[:2] == (20, 200) and wide.mean() > 200
    tall = ocr.crop_line(img, np.array([[40, 50], [60, 50], [60, 150], [40, 150]], np.float32))   # 20 x 100: turned into a wide line
    assert tall.shape[0] < tall.shape[1]


def test_rec_batches_sort_pad_and_normalize():
    crops = [np.full((24, 24 * r, 3), 255, np.uint8) for r in (2, 30, 3, 1, 5, 2, 4)]   # aspect ratios, 7 lines
    bs = ocr.rec_batches(crops)
    assert [len(i) for i, _ in bs] == [6, 1]
    idx, x = bs[0]
    assert list(idx) == [3, 0, 5, 2, 6, 4] and x.shape == (6, 3, 48, 320) and x.dtype == np.float32     # narrowest first, 320 = 48 * 6.67 minimum
    assert x[0, :, :, :48].min() == pytest.approx(1.0) and x[0, :, :, 48:].max() == 0.0                  # white -> 1.0, padding 0
    assert bs[1][1].shape == (1, 3, 48, 48 * 30)                                                         # the widest line sets its own width


def test_ctc_decode():
    chars = ["blank", "a", "b", "c", " "]
    assert ocr.ctc_decode(np.array([0, 1, 1, 0, 1, 2, 2, 4, 0]), np.array([.5, .9, .7, .5, .8, .6, .6, .4, .5]), chars) == ("aab ", 0.675)
    assert ocr.ctc_decode(np.zeros(5, np.int64), np.ones(5), chars) == ("", 0.0)


def test_plan_groups_cover_every_batch_once():
    shapes = [[6, 3, 48, 320], [6, 3, 48, 640], [2, 3, 48, 1200], [6, 3, 48, 320], [1, 3, 48, 4000]]
    gs = npu_ocr.plan_groups(shapes, 2, [92, 130, 182, 256, 358])
    assert len(gs) == 2 and sorted(i for g, _, _ in gs for i in g) == list(range(5))
    for g, K, q in gs:
        lad = [92, 130, 182, 256, 358]
        assert q == sum(npu_ocr.batch_q(shapes[i]) for i in g) and npu_ocr.qcap(K) >= q                # the smallest bucket that holds the group
        assert K == 92 or npu_ocr.qcap(lad[lad.index(K) - 1]) < q
    assert len(npu_ocr.plan_groups(shapes, 1, [92, 130, 182, 256, 358])) == 1
    with pytest.raises(ValueError):
        npu_ocr.plan_groups([[16, 3, 48, 4096]], 1, [92, 130, 182, 256, 358])


def test_fits():
    z = lambda n, w: np.zeros((n, 3, 48, w), np.float32)
    assert npu_ocr.fits([z(6, 320)]) and not npu_ocr.fits([]) and not npu_ocr.fits([z(6, 8)]) and not npu_ocr.fits([z(6, 4100)])
    assert not npu_ocr.fits([z(17, 320)]) and not npu_ocr.fits([np.zeros((6, 1, 48, 320), np.float32)])


# ---------------------------------------------------------------------------------------------- PpOcr with fakes
class Sess:
    """stands in for an onnxruntime session"""
    def __init__(self, fn): self.fn = fn
    def get_inputs(self): return [type("I", (), {"name": "x"})]
    def run(self, _, feed): return [self.fn(feed["x"])]


def dark_text_det(x):
    """fake detector: the dark pixels of the (normalized) input, smeared sideways so that the letters of a line join"""
    dark = ((x[0].min(axis=0) < -0.5).astype(np.uint8))
    return (cv2.dilate(dark, np.ones((3, 31), np.uint8)).astype(np.float32) * 0.9)[None, None]


class FakeNpu:
    def __init__(self, fail=None): self.calls, self.fail, self.stats = 0, fail, {"last": {"dev_ms": 7.0}}
    def rec(self, bs):
        self.calls += 1
        if self.fail:
            raise self.fail
        return fake_rec(bs)


class Hang(RuntimeError):
    pass


def fake_rec(bs):
    """every line reads "ab": frames blank a a blank b (+ blank up to the width)"""
    out = []
    for x in bs:
        t = -(-x.shape[3] // 4)
        idx = np.zeros((x.shape[0], t), np.uint16); idx[:, 1:3] = 1; idx[:, 4] = 2
        out.append((idx, np.full((x.shape[0], t), 0.9, np.float16)))
    return out


def text_page():
    img = Image.new("RGB", (700, 400), "white"); d = ImageDraw.Draw(img); f = ImageFont.load_default(size=30)
    for y, t in ((60, "HELLO WORLD"), (180, "SECOND LINE"), (300, "THIRD")):
        d.text((50, y), t, fill="black", font=f)
    return img


def make(npu=None, min_q=1):
    o = ocr.PpOcr.__new__(ocr.PpOcr)
    o.det, o.chars, o.npu, o.min_q, o.hang, o.name = Sess(dark_text_det), ["blank", "a", "b", " "], npu, min_q, None, "cpu"
    o.rec_cpu = fake_rec
    return o


def test_ppocr_pipeline_lines_boxes_and_cpu_backend():
    lines, backend, tm = make().recognize(text_page())
    assert backend == "cpu" and [l["text"] for l in lines] == ["ab"] * 3 and set(tm) == {"det", "rec", "total"}
    ys = [min(p[1] for p in l["box"]) for l in lines]
    assert ys == sorted(ys) and all(abs(y - c) < 40 for y, c in zip(ys, (60, 180, 300)))      # top to bottom, near the drawn text
    assert all(len(l["box"]) == 4 and l["score"] == pytest.approx(0.9, abs=0.001) for l in lines)
    assert lines[0]["box"][0][0] < 50 < lines[0]["box"][1][0]                                 # the box covers the text and grows beyond it


def test_ppocr_no_text_and_big_image_scale():
    o = make()
    assert o.recognize(Image.new("RGB", (300, 200), "white"))[0] == []
    small = o.recognize(text_page())[0]
    big = o.recognize(text_page().resize((2800, 1600)))[0]                                    # longest side 2800 > 2000: shrunk for detection, boxes in 2800 x 1600 pixels
    assert len(big) == 3
    for a, b in zip(small, big):
        assert max(p[0] for p in b["box"]) == pytest.approx(4 * max(p[0] for p in a["box"]), rel=0.15)


def test_ppocr_npu_routing_and_hang_fallback():
    n = make(FakeNpu(), min_q=1)
    lines, backend, tm = n.recognize(text_page())
    assert backend == "npu" and tm["npu"] == 7.0 and n.npu.calls == 1 and [l["text"] for l in lines] == ["ab"] * 3
    assert n.recognize(text_page(), npu=False)[1] == "cpu" and n.npu.calls == 1               # the app can keep one request off the NPU
    assert make(FakeNpu(), min_q=10 ** 9).recognize(text_page())[1] == "cpu"                  # small page: CPU
    h = make(FakeNpu(fail=Hang("run state 3 after 4.00 s")), min_q=1)
    lines, backend, _ = h.recognize(text_page())
    assert backend == "cpu" and "run state 3" in h.hang and [l["text"] for l in lines] == ["ab"] * 3
    h.recognize(text_page()); assert h.npu.calls == 1                                         # never touched again
    e = make(FakeNpu(fail=ValueError("boom")), min_q=1)
    with pytest.raises(ValueError):
        e.recognize(text_page())
    assert e.hang is None


@pytest.mark.skipif(not os.environ.get("OCR_MODEL_DIR"), reason="OCR_MODEL_DIR (the PP-OCRv6 small det + rec onnx) is not set")
def test_real_models():
    img = Image.new("RGB", (900, 300), "white"); d = ImageDraw.Draw(img); f = ImageFont.load_default(size=48)
    d.text((40, 40), "Hello World 2026", fill="black", font=f); d.text((40, 150), "xdnakit OCR test", fill="black", font=f)
    lines, backend, tm = ocr.PpOcr(os.environ["OCR_MODEL_DIR"]).recognize(img)
    assert backend == "cpu" and [l["text"].lower().replace(" ", "") for l in lines] == ["helloworld2026", "xdnakitocrtest"], lines
