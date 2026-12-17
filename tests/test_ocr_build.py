# SPDX-License-Identifier: Apache-2.0
"""OCR artifact build: design names, shapes and the planner for the 25 designs (no toolchain, no NPU, no onnx needed)."""
import os
import sys

import pytest

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from ocr import o3d  # noqa: E402


def test_25_design_names_are_unique_and_parse_back():
    pairs = [(sh, K) for K in o3d.LADDER for sh in o3d.SH]
    names = [o3d.dname(sh, K) for sh, K in pairs]
    assert len(names) == len(set(names)) == 25
    assert "ocr_o3d_s96_h184_x128_t128" in names and "ocr_o3d_c384_h179_x256_t128" in names and "ocr_o3d_a96_h92_x128_t128" in names
    for n, (sh, K) in zip(names, pairs):
        assert o3d.parse(n)[0] == sh and o3d.parse(n)[3] == 128


def test_segments_use_the_five_shapes_in_order():
    assert len(o3d.SEGSHAPE) == 13 and o3d.SEGSHAPE[:4] == ["s96"] * 3 + ["a96"] and set(o3d.SEGSHAPE) == set(o3d.SH)
    cx, px, ct, pt, cy, py = o3d.dims("b192", 256)
    assert (cx, px, ct, cy) == (256, 256, 384, 256)            # 192 channels stored in a plane of 256, residual shape keeps x and y alike


def test_plan_of_the_smallest_design_has_the_two_layers():
    g, cost = o3d.plan("s96", 184, 128, 128)
    assert g["output"] == "y" and g["inputs"]["x"] == [184, 256, 128] and cost > 0
    assert {d["src"] for d in g["layers"]} == {"up", "dn"} and [d["act"] for d in g["layers"] if "act" in d] == ["gelu"]
