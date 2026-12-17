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


def test_plan_groups_big_page_is_fast_and_covers_every_batch_once():
    import time
    shapes = [[6, 3, 48, 100 + 7 * i % 3000] for i in range(500)]
    t = time.perf_counter(); gs = npu_ocr.plan_groups(shapes, 3, [92, 130, 182, 256, 358])
    assert time.perf_counter() - t < 1.0                                      # the exact search needs minutes at this size
    assert sorted(i for g, _, _ in gs for i in g) == list(range(500)) and all(npu_ocr.qcap(K) >= q for _, K, q in gs)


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
    ladder = [92, 130, 182, 256, 358]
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


# ---------------------------------------------------------------------------------------------- review fixes
def test_det_input_thin_image_stays_small():
    x = ocr.det_input(np.zeros((1, 2000, 3), np.uint8))
    assert x.shape == (1, 3, 32, 4000)                                         # was 736 x 1472000 (12 GiB)
    assert ocr.det_input(np.zeros((2000, 1, 3), np.uint8)).shape == (1, 3, 4000, 32)
    assert ocr.det_input(np.zeros((300, 500, 3), np.uint8)).shape == (1, 3, 736, 1216)      # normal image: only the shortest side is raised


def test_sort_boxes_rows_do_not_chain():
    def box(x, y): return np.array([[x, y], [x + 50, y], [x + 50, y + 20], [x, y + 20]], np.float32)
    items = [(box(50, 0), "A"), (box(100, 9), "B"), (box(0, 18), "C")]
    assert [i[1] for i in ocr.sort_boxes(items)] == ["A", "B", "C"]              # C is 18 px below the first box of the row: its own row


def test_transparent_png_text_is_read_on_white():
    img = Image.new("RGBA", (700, 400), (0, 0, 0, 0)); d = ImageDraw.Draw(img); f = ImageFont.load_default(size=30)
    for y in (60, 180, 300):
        d.text((50, y), "HELLO WORLD", fill=(0, 0, 0, 255), font=f)
    lines, backend, _ = make().recognize(img)
    assert len(lines) == 3                                                       # black text on a transparent background used to be all black: no line


def test_fits_uses_the_ladder_of_the_manifest():
    z = np.zeros((16, 3, 48, 1200), np.float32)                                # Q = 4800
    assert npu_ocr.fits([z], [92, 358]) and not npu_ocr.fits([z], [92])        # qcap(92) = 3925


# ---- NpuOcr on a fake device (no pyxrt, no NPU): hang containment and the arena slots
import queue  # noqa: E402
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402


class FakeBO:
    def __init__(self, dev, size=0, *a):
        self.dev, self.buf = dev, np.zeros(size + 64, np.uint8)
        self.off = (-self.buf.ctypes.data) % 64
    def map(self): return self.buf[self.off:]
    def sync(self, *a):
        self.dev.syncs += 1
        if self.dev.sync_fail == self.dev.syncs:
            raise RuntimeError("submit failed")
    def write(self, *a): pass


class FakeBoFactory:
    host_only, cacheable = 1, 2
    def __init__(self, dev): self.dev = dev
    def __call__(self, dev, size, flags, gid): return FakeBO(self.dev, size)


class FakeRun:
    def __init__(self, st): self.st = st
    def wait(self, ms): return self.st


class FakeDev:
    """counts device calls; call number `bad_at` completes with state 3, sync number `sync_fail` raises"""
    def __init__(self, bad_at=None, sync_fail=None):
        self.calls, self.syncs, self.bad_at, self.sync_fail, self.lock = 0, 0, bad_at, sync_fail, threading.Lock()
        self.bo = FakeBoFactory(self)
    def group_id(self, n): return n
    def __call__(self, *a):
        with self.lock:
            self.calls += 1
            return FakeRun(3 if self.calls == self.bad_at else 4)


class NoConv:
    def pack(self, *a): pass
    def unpack(self, *a): pass


def make_npu(dev, slots=2):
    n = npu_ocr.NpuOcr.__new__(npu_ocr.NpuOcr)
    n.ms, n.ladder, n.x, n.dev, n.k, n.OK, n.TO, n.FR = 100, [92, 130, 182, 256, 358], dev, dev, dev, 4, 0, 1
    n.m = {"arena": {"a": 4096, "y": 4096}}; n.conv, n.dev_lock, n.pool, n._pool, n.stats = NoConv(), threading.Lock(), ThreadPoolExecutor(3), {}, {}
    n.arena, n.free, n.dead = [], queue.Queue(), None
    reg = {"off": 0, "bytes": 1}
    n.designs = {(sh, K): npu_ocr._Design(dict(name=f"{sh}{K}", shape=sh, K=K, H=K, px=128, py=128, cap=10 ** 9, x=reg, y=reg, seg_w={}))
                 for sh in npu_ocr.COUT for K in n.ladder}
    n.designs_dev = {k: ((object(), 1), {j: object() for j in range(13)}) for k in n.designs}
    n._run1 = lambda name, x: np.zeros((x.shape[0], 5, 7), np.float32) if name == "tail" else np.zeros((x.shape[0], 8, 1, 4), np.float32)
    n.ensure_slots(slots)
    return n


def page(nb=4, n=6, w=320): return [np.zeros((n, 3, 48, w), np.float32) for _ in range(nb)]


def test_npuocr_runs_a_page_on_the_fake_device():
    d = FakeDev(); n = make_npu(d)
    res = n.rec(page())
    assert len(res) == 4 and all(i.shape == (6, 5) and p.shape == (6, 5) for i, p in res) and d.calls == 13 * n.stats["last"]["groups"]


def test_npuocr_hang_stops_all_groups_and_every_later_page():
    d = FakeDev(bad_at=5); n = make_npu(d, 3)
    with pytest.raises(npu_ocr.Hang):
        n.rec(page(8))
    assert d.calls == 5 and n.dead                                              # no device call after the failed one, from any group
    with pytest.raises(npu_ocr.Hang):
        n.rec(page())
    assert d.calls == 5                                                         # the next page does not touch the device


def test_npuocr_sync_failure_is_a_hang_not_a_plain_error():
    d = FakeDev(); n = make_npu(d, 3); d.sync_fail = d.syncs + 3                # the 3rd sync of the run
    with pytest.raises(npu_ocr.Hang) as e:
        n.rec(page())
    assert "submit failed" in str(e.value) and n.dead
    calls = d.calls
    with pytest.raises(npu_ocr.Hang):
        n.rec(page())
    assert d.calls == calls


def test_npuocr_a_hang_is_not_masked_by_another_group_error():
    n = make_npu(FakeDev(), 3)
    def group(slot, idx, K, pg, res, acc):
        if idx[0] == 0:
            raise ValueError("batch too large")
        n.dead = "run state 3"; raise npu_ocr.Hang("run state 3")
    n._group = group
    with pytest.raises(npu_ocr.Hang):
        n.rec(page(6), ng=3)


def test_npuocr_arena_slots_stay_at_three_for_a_page_with_many_groups():
    d = FakeDev(); n = make_npu(d, 1)
    big = page(20, 6, 2000)                                                     # Q = 60000: more than 3 groups after the chunking
    res = n.rec(big)
    assert n.stats["last"]["groups"] > 3 and len(n.arena) == 3 and all(r is not None for r in res)
    assert n.free.qsize() == 3                                                  # every slot came back


def test_npuocr_refuses_a_manifest_that_does_not_fit_the_pack_library():
    n = make_npu(FakeDev())
    for d in n.designs.values():
        d.x = {"off": 0, "bytes": 1 << 40}; d.y = {"off": 0, "bytes": 1 << 40}; d.cap = d.H * 256
    n.check_designs()
    d0 = n.designs[("s96", 92)]; d0.x = {"off": 32, "bytes": 1 << 40}
    with pytest.raises(ValueError):
        n.check_designs()
    d0.x = {"off": 0, "bytes": 100}
    with pytest.raises(ValueError):
        n.check_designs()
    d0.x = {"off": 0, "bytes": 1 << 40}; d0.cap = 5
    with pytest.raises(ValueError):
        n.check_designs()
    del n.designs[("s96", 92)]
    with pytest.raises(ValueError):
        n.check_designs()


# ---- the pack library (runtime/ocr_pack.c): needs cc and AVX-512 on the host
def test_pack_library_matches_numpy_bf16(tmp_path):
    import shutil
    import subprocess
    avx = os.path.exists("/proc/cpuinfo") and "avx512f" in open("/proc/cpuinfo").read()
    if not shutil.which("cc") or not avx:
        pytest.skip("needs cc and an AVX-512 host")
    so = tmp_path / "ocr_pack.so"
    subprocess.run(["cc", "-O3", "-mavx512f", "-mavx512bw", "-mavx512vl", "-shared", "-fPIC", "-pthread", "-o", str(so),
                    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime", "ocr_pack.c")], check=True)
    conv = npu_ocr.Conv(str(so)); H, PS, C = 2, 128, 192
    rng = np.random.default_rng(1)
    bs = [rng.standard_normal((2, C, 3, 5)).astype(np.float32), rng.standard_normal((1, C, 4, 4)).astype(np.float32)]
    def bf(a):
        u = a.view(np.uint32); return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    pstride = H * 256 * PS; raw = np.zeros(2 * pstride + 64, np.uint16); off = (-raw.ctypes.data % 64) // 2; dst = raw[off:off + 2 * pstride]
    conv.pack(bs, dst, PS, H)
    flat = np.concatenate([b.transpose(0, 2, 3, 1).reshape(-1, C) for b in bs])             # pixels batch by batch, image by image
    for p in range(2):
        got = dst[p * pstride:p * pstride + len(flat) * PS].reshape(len(flat), PS)
        assert np.array_equal(got[:, :C - p * PS if p == 1 else PS], bf(np.ascontiguousarray(flat[:, p * PS:(p + 1) * PS]))[:, :C - p * PS if p == 1 else PS])
    outs = [np.zeros_like(b) for b in bs]
    conv.unpack(outs, dst, PS, H)
    for b, o in zip(bs, outs):
        assert np.array_equal(o, (bf(np.ascontiguousarray(b)).astype(np.uint32) << np.uint32(16)).view(np.float32))
