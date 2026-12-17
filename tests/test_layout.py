# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Pre/post-processing of the layout model and the bf16 helpers of the NPU runner (numpy only)."""
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from runtime.npu_backbone import from_bf16_bits, to_bf16_bits  # noqa: E402
from server import layout as L  # noqa: E402


def test_classes_match_the_model_card():
    assert len(L.CLASSES) == 17 and L.CLASSES[0] == "Caption" and L.CLASSES[8] == "Table" and L.CLASSES[16] == "Key-Value Region"


def test_preprocess_shape_range_and_channel_order():
    img = Image.new("RGB", (100, 50), (255, 0, 51))
    x = L.preprocess(img)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32 and x.flags.c_contiguous
    assert np.allclose(x[0, :, 7, 9], [1.0, 0.0, 51 / 255], atol=1e-6)
    assert L.preprocess(Image.new("L", (10, 10), 128)).shape == (1, 3, 640, 640)   # grey -> RGB


def test_postprocess_threshold_order_and_box_scaling():
    q, c = 300, 17
    logits = np.full((q, c), -20.0, np.float32)
    boxes = np.zeros((q, 4), np.float32)
    logits[5, 8], boxes[5] = 3.0, (0.5, 0.5, 0.5, 0.2)      # Table, sigmoid(3) = 0.9526
    logits[9, 3], boxes[9] = 1.0, (0.25, 0.75, 0.1, 0.1)    # List-item, 0.7311
    logits[9, 4] = 0.0                                      # second class of the same query: 0.5 <= 0.6, dropped
    logits[1, 0] = -1.0                                     # 0.2689: below the threshold
    r = L.postprocess(logits, boxes, 200, 100)
    assert [(b["label"], b["label_id"]) for b in r] == [("Table", 8), ("List-item", 3)]
    assert r[0]["score"] == 0.9526 and r[1]["score"] == 0.7311
    assert r[0]["box"] == [50.0, 40.0, 150.0, 60.0]
    assert r[1]["box"] == [40.0, 70.0, 60.0, 80.0]
    assert [b["label"] for b in L.postprocess(logits, boxes, 200, 100, threshold=0.4)] == ["Table", "List-item", "Page-footer"]
    assert L.postprocess(np.full((q, c), -20.0, np.float32), boxes, 10, 10) == []


def test_bf16_rounding_is_nearest_even():
    x = np.array([1.0, -2.5, 0.0, 65504.0, 1.00390625, 1.01171875], np.float32)
    # 1.00390625 = 0x3F808000 is a tie -> even (0x3F80); 1.01171875 = 0x3F818000 is a tie -> even (0x3F82)
    assert to_bf16_bits(x).tolist() == [0x3F80, 0xC020, 0x0000, 0x4780, 0x3F80, 0x3F82]
    assert np.array_equal(from_bf16_bits(to_bf16_bits(x[:3])), x[:3])


def test_bf16_matches_torch():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(0).standard_normal(5000).astype(np.float32) * 10
    t = torch.from_numpy(x).to(torch.bfloat16).float().numpy()
    assert np.array_equal(from_bf16_bits(to_bf16_bits(x)), t)
