# SPDX-License-Identifier: Apache-2.0
"""PP-OCRv6 (small) text detection + recognition. Detection always runs on the CPU (onnxruntime). Recognition runs on the NPU
(runtime/npu_ocr.py) when an NpuOcr is given and the page is big enough, else on the CPU (onnxruntime). After an NPU hang the
NPU is not used again (reboot the machine; docs/safety.md) and recognition stays on the CPU.

The image handling follows the RapidOCR 3.x defaults for PP-OCRv6 (Apache-2.0, NOTICE): BGR input, the longest side limited to
2000 px, the shortest side at least 736 px for detection, DB post-processing (thresh 0.3, box_thresh 0.5, unclip 1.6), boxes
sorted top to bottom then left to right, line crops of height 48, batches of 6 lines sorted by width, CTC decode with the
character list stored in the rec model. There is no angle classifier: lines upside down are not recognised.
"""
import math
import os
import time

import numpy as np
from PIL import Image

from runtime.npu_ocr import batch_q, fits

MODEL_ID = "pp-ocrv6-small"
DET_FILE, REC_FILE = "PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx"
MAX_SIDE, DET_MIN_SIDE, DET_MAX_SIDE = 2000, 736, 4000      # the shortest side is raised to DET_MIN_SIDE, the longest stays below DET_MAX_SIDE
THRESH, BOX_THRESH, UNCLIP, MIN_SIZE, MAX_CANDIDATES = 0.3, 0.5, 1.6, 3, 1000
REC_H, REC_W, REC_BATCH = 48, 320, 6
MIN_Q = 10600                    # smaller pages (Q = sum over batches of lines * ceil(W / 4)) are faster on the CPU: the NPU has a fixed cost


def _session(path, threads):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = int(threads); o.inter_op_num_threads = 1; o.log_severity_level = 3
    o.enable_cpu_mem_arena = False; o.enable_mem_pattern = False
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------------------------------- detection
def det_input(bgr):
    """BGR uint8 [h, w, 3] -> f32 [1, 3, H, W], H and W multiples of 32, shortest side >= DET_MIN_SIDE."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(DET_MIN_SIDE / min(h, w), DET_MAX_SIDE / max(h, w)) if min(h, w) < DET_MIN_SIDE else 1.0     # a thin image (1 x 2000) must not become 736 x 1472000
    H, W = max(32, int(round(int(h * r) / 32) * 32)), max(32, int(round(int(w * r) / 32) * 32))
    x = (cv2.resize(bgr, (W, H)).astype(np.float32) / 255 - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _mini_box(rect):
    """cv2 rotated rect -> (4 points ordered tl, tr, br, bl as the DB post-process does, shortest side)"""
    import cv2
    p = sorted(cv2.boxPoints(rect), key=lambda q: q[0])
    i1, i4 = (0, 1) if p[1][1] > p[0][1] else (1, 0)
    i2, i3 = (2, 3) if p[3][1] > p[2][1] else (3, 2)
    return np.array([p[i1], p[i2], p[i3], p[i4]]), min(rect[1])


def _score(pred, box):
    import cv2
    h, w = pred.shape
    x0, x1 = np.clip([np.floor(box[:, 0].min()), np.ceil(box[:, 0].max())], 0, w - 1).astype(int)
    y0, y1 = np.clip([np.floor(box[:, 1].min()), np.ceil(box[:, 1].max())], 0, h - 1).astype(int)
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(mask, (box - [x0, y0]).reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(pred[y0:y1 + 1, x0:x1 + 1], mask)[0]


def _order_clockwise(p):
    xs = p[np.argsort(p[:, 0])]
    l, r = xs[:2][np.argsort(xs[:2, 1])], xs[2:][np.argsort(xs[2:, 1])]
    return np.array([l[0], r[0], r[1], l[1]], np.float32)


def det_boxes(pred, src_h, src_w):
    """DB output [1, 1, H, W] -> [(4x2 float32 box in the source image, score)], unsorted."""
    import cv2
    pred = pred[0, 0]
    h, w = pred.shape
    mask = cv2.dilate((pred > THRESH).astype(np.uint8), np.ones((2, 2), np.uint8)) * 255
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    out = []
    for c in contours[:MAX_CANDIDATES]:
        rect = cv2.minAreaRect(c)
        pts, side = _mini_box(rect)
        if side < MIN_SIZE:
            continue
        score = _score(pred, pts)
        if score < BOX_THRESH:
            continue
        # unclip: the DB polygon offset of a rectangle by d is the rectangle grown by d on every side (d = area * ratio / perimeter)
        (cx, cy), (rw, rh), ang = rect
        d = rw * rh * UNCLIP / (2 * (rw + rh)) if rw + rh > 0 else 0
        box, side = _mini_box(((cx, cy), (rw + 2 * d, rh + 2 * d), ang))
        if side < MIN_SIZE + 2:
            continue
        box[:, 0] = np.clip(np.round(box[:, 0] / w * src_w), 0, src_w)
        box[:, 1] = np.clip(np.round(box[:, 1] / h * src_h), 0, src_h)
        box = _order_clockwise(box.astype(np.int32).astype(np.float32))
        box[:, 0] = np.clip(box[:, 0], 0, src_w - 1)
        box[:, 1] = np.clip(box[:, 1], 0, src_h - 1)
        if int(np.linalg.norm(box[0] - box[1])) <= 3 or int(np.linalg.norm(box[0] - box[3])) <= 3:
            continue
        out.append((box, score))
    return out


def sort_boxes(items):
    """top to bottom, then left to right inside a line (a box shares the line of the first box of that line when its top edge is < 10 px lower)"""
    if not items:
        return items
    b = np.array([i[0] for i in items])
    o = np.argsort(b[:, 0, 1], kind="stable")
    line, start, ln = [], None, -1
    for y in b[o, 0, 1]:
        if start is None or y - start >= 10:
            start, ln = y, ln + 1
        line.append(ln)
    return [items[i] for i in o[np.lexsort((b[o, 0, 0], np.array(line)))]]


def crop_line(bgr, box):
    import cv2
    wd = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    ht = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    std = np.array([[0, 0], [wd, 0], [wd, ht], [0, ht]], np.float32)
    dst = cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(box, std), (wd, ht), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(dst) if ht / wd >= 1.5 else dst            # a tall crop is a vertical line


# ---------------------------------------------------------------------------------------------- recognition
def rec_batches(crops):
    """line crops -> ([(order, f32 batch [N, 3, 48, W])], ...): sorted by width, REC_BATCH lines per batch, padded to the widest line"""
    import cv2
    order = np.argsort([c.shape[1] / c.shape[0] for c in crops], kind="stable")
    out = []
    for a in range(0, len(crops), REC_BATCH):
        idx = order[a:a + REC_BATCH]
        ratio = max([REC_W / REC_H] + [crops[i].shape[1] / crops[i].shape[0] for i in idx])
        W = int(REC_H * ratio); x = np.zeros((len(idx), 3, REC_H, W), np.float32)
        for n, i in enumerate(idx):
            h, w = crops[i].shape[:2]
            rw = min(W, math.ceil(REC_H * w / h))
            x[n, :, :, :rw] = (cv2.resize(crops[i], (rw, REC_H)).astype(np.float32).transpose(2, 0, 1) / 255 - 0.5) / 0.5
        out.append((idx, x))
    return out


def ctc_decode(idx, prob, chars):
    """idx [T] (blank = 0), prob [T] -> (text, mean probability of the kept frames)"""
    keep = np.ones(len(idx), bool); keep[1:] = idx[1:] != idx[:-1]; keep &= idx != 0
    return "".join(chars[i] for i in idx[keep]), (round(float(np.mean(prob[keep].astype(np.float32))), 5) if keep.any() else 0.0)


class PpOcr:
    """model_dir holds PP-OCRv6_det_small.onnx and PP-OCRv6_rec_small.onnx (tools/prepare_ocr.py). npu: an NpuOcr or None."""
    model_id = MODEL_ID

    def __init__(self, model_dir, npu=None, threads=None, min_q=MIN_Q):
        threads = threads or min(8, os.cpu_count() or 1)
        self.det = _session(os.path.join(model_dir, DET_FILE), threads)
        self.rec_s = _session(os.path.join(model_dir, REC_FILE), threads)
        # the CTC table is stored in the model: blank first, then the model's characters, then the space
        self.chars = ["blank"] + self.rec_s.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
        out = self.rec_s.get_outputs()[0].shape[-1]
        if isinstance(out, int) and out != len(self.chars):
            raise ValueError(f"the rec model has {out} outputs, its character table {len(self.chars)} entries")
        self.npu, self.min_q, self.hang = npu, min_q, None
        self.name = "npu" if npu is not None else "cpu"

    def rec_cpu(self, batches):
        out = []
        for x in batches:
            o = self.rec_s.run(None, {self.rec_s.get_inputs()[0].name: x})[0]
            out.append((o.argmax(-1), o.max(-1)))
        return out

    def _rec(self, batches, npu):
        """-> (results per batch, "npu"|"cpu", device ms). A hang is kept in self.hang; the request is then served on the CPU."""
        if npu and self.npu is not None and self.hang is None and sum(batch_q(x.shape) for x in batches) >= self.min_q:
            if fits(batches, self.npu.ladder):
                try:
                    return self.npu.rec(batches), "npu", self.npu.stats["last"]["dev_ms"]
                except RuntimeError as e:
                    if type(e).__name__ != "Hang":
                        raise
                    self.hang = str(e)
        return self.rec_cpu(batches), "cpu", None

    def recognize(self, img, npu=True):
        """PIL image -> (lines [{"box": [[x, y] x4], "text", "score"}], backend used for the recognition, timings ms).
        npu=False keeps this request off the NPU."""
        t0 = time.perf_counter()
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):      # transparent background: white, not black
            bg = Image.new("RGBA", img.size, "white"); bg.alpha_composite(img.convert("RGBA")); img = bg
        r = min(1.0, MAX_SIDE / max(img.size))
        img = img.convert("RGB")
        if r < 1:                                                                           # shrink before the numpy copies
            img = img.resize((max(1, round(img.width * r)), max(1, round(img.height * r))), Image.BILINEAR)
        a = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
        h, w = a.shape[:2]
        pred = self.det.run(None, {self.det.get_inputs()[0].name: det_input(a)})[0]
        items = sort_boxes(det_boxes(pred, h, w))
        t1 = time.perf_counter()
        crops = [crop_line(a, b) for b, _ in items]
        texts = [("", 0.0)] * len(crops); backend, dev = "cpu", None
        if crops:
            bs = rec_batches(crops)
            res, backend, dev = self._rec([x for _, x in bs], npu)
            for (idx, _), (ids, pr) in zip(bs, res):
                for n, i in enumerate(idx):
                    texts[i] = ctc_decode(ids[n], pr[n], self.chars)
        t2 = time.perf_counter()
        lines = [{"box": [[round(float(x) / r, 1), round(float(y) / r, 1)] for x, y in b], "text": t, "score": s}
                 for (b, _), (t, s) in zip(items, texts) if t]
        tm = {"det": (t1 - t0) * 1e3, "rec": (t2 - t1) * 1e3}
        if dev is not None:
            tm["npu"] = dev
        tm["total"] = (time.perf_counter() - t0) * 1e3
        return lines, backend, tm
