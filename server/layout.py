# SPDX-License-Identifier: Apache-2.0
"""docling-layout-heron (RT-DETRv2, ResNet-50vd backbone) page layout. numpy + Pillow for pre/post processing;
torch + transformers only inside HeronLayout (the encoder/decoder run on the CPU, the backbone on the NPU or the CPU).

Pre-processing = the model's image processor: RGB, resize to 640x640 (bilinear, no aspect ratio), x / 255, no mean/std.
Post-processing = RTDetrImageProcessor.post_process_object_detection: sigmoid scores, top 300 over (query, class),
boxes cx,cy,w,h -> x0,y0,x1,y1 in pixels of the original image, keep score > threshold.
"""
import time
from types import SimpleNamespace

import numpy as np

SIZE = 640
MODEL_ID = "docling-layout-heron"
DEFAULT_THRESHOLD = 0.6                                     # the value of the model card
CLASSES = ["Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header", "Picture", "Section-header",
           "Table", "Text", "Title", "Document Index", "Code", "Checkbox-Selected", "Checkbox-Unselected", "Form",
           "Key-Value Region"]                              # id2label order of the model's config.json


def preprocess(img):
    """PIL image -> float32 [1, 3, 640, 640] in 0..1."""
    from PIL import Image
    a = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.float32) / np.float32(255)
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def postprocess(logits, boxes, width, height, threshold=DEFAULT_THRESHOLD):
    """logits [Q, C], boxes [Q, 4] (cx, cy, w, h in 0..1) -> list of {label, label_id, score, box}, best first."""
    q, c = logits.shape
    s = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    top = np.argsort(-s.reshape(-1), kind="stable")[:q]
    out = []
    for i in top:
        sc = float(s.reshape(-1)[i])
        if sc <= threshold:
            break
        cx, cy, w, h = (float(v) for v in boxes[i // c])
        out.append({"label": CLASSES[i % c], "label_id": int(i % c), "score": round(sc, 4),
                    "box": [round(v, 2) for v in ((cx - w / 2) * width, (cy - h / 2) * height,
                                                  (cx + w / 2) * width, (cy + h / 2) * height)]})
    return out


class HeronLayout:
    """name = "npu" | "cpu": where the ResNet backbone runs. backbone = an object with features(x) -> [S3, S4, S5]
    (runtime/npu_backbone.py NpuBackbone), or None for the stock torch backbone."""
    model_id = MODEL_ID

    def __init__(self, model_dir, backbone=None, threads=None):
        import torch
        from transformers import RTDetrV2ForObjectDetection
        self.torch, self.backbone = torch, backbone
        self.name = "npu" if backbone is not None else "cpu"
        if threads:
            torch.set_num_threads(threads)
        self.model = RTDetrV2ForObjectDetection.from_pretrained(model_dir).eval()
        if backbone is not None:                           # the same hook docling's engine uses: only the backbone forward
            def fwd(pixel_values, **kw):
                feats = backbone.features(pixel_values.numpy())
                return SimpleNamespace(feature_maps=tuple(torch.from_numpy(f) for f in feats))
            self.model.model.backbone.model.forward = fwd

    def detect(self, img, threshold=DEFAULT_THRESHOLD):
        t0 = time.perf_counter()
        x = preprocess(img)
        t1 = time.perf_counter()
        with self.torch.inference_mode():
            o = self.model(pixel_values=self.torch.from_numpy(x))
        t2 = time.perf_counter()
        boxes = postprocess(o.logits[0].numpy(), o.pred_boxes[0].numpy(), img.width, img.height, threshold)
        tm = {"preprocess": (t1 - t0) * 1e3, "model": (t2 - t1) * 1e3}
        if self.backbone is not None:                      # the device part of "model": the NPU runs only, no packing
            tm["npu"] = self.backbone.last_npu_s * 1e3
        tm["total"] = (time.perf_counter() - t0) * 1e3
        return boxes, tm
