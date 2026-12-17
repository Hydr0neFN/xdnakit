# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""HeronLayout (CPU backbone) against the Hugging Face reference pipeline on a real model. Skipped unless
HERON_MODEL_DIR (tools/prepare_model.py OUT/model) is set and torch + transformers are installed.
HERON_TEST_IMAGE = a page image (default: a synthetic page drawn here)."""
import os
import sys

import pytest
from PIL import Image, ImageDraw

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
MODEL = os.environ.get("HERON_MODEL_DIR")
pytestmark = pytest.mark.skipif(not MODEL, reason="HERON_MODEL_DIR not set")


def page():
    if os.environ.get("HERON_TEST_IMAGE"):
        return Image.open(os.environ["HERON_TEST_IMAGE"]).convert("RGB")
    im = Image.new("RGB", (850, 1100), "white")
    d = ImageDraw.Draw(im)
    d.text((300, 60), "A Title For The Page", fill="black")
    for i in range(18):
        d.text((100, 150 + 22 * i), "Body text line number %d of the synthetic page used by the test" % i, fill="black")
    d.rectangle((100, 600, 750, 900), outline="black")
    for i in range(1, 6):
        d.line((100, 600 + 60 * i, 750, 600 + 60 * i), fill="black")
        d.line((100 + 130 * i, 600, 100 + 130 * i, 900), fill="black")
    return im


def test_matches_the_hf_reference():
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from server.layout import CLASSES, HeronLayout
    img, thr = page(), 0.1
    ours, tim = HeronLayout(MODEL).detect(img, thr)
    proc = tf.RTDetrImageProcessor.from_pretrained(MODEL)
    model = tf.RTDetrV2ForObjectDetection.from_pretrained(MODEL).eval()
    with torch.no_grad():
        o = model(**proc(images=[img], return_tensors="pt"))
    ref = proc.post_process_object_detection(o, target_sizes=torch.tensor([img.size[::-1]]), threshold=thr)[0]
    assert len(ours) == len(ref["scores"]) > 0
    for b, s, lab, box in zip(ours, ref["scores"], ref["labels"], ref["boxes"]):
        assert b["label"] == CLASSES[int(lab)] and abs(b["score"] - float(s)) < 2e-3
        assert max(abs(x - float(y)) for x, y in zip(b["box"], box)) < 1.0       # pixels: PIL vs torch resize
    assert tim["total"] > 0
