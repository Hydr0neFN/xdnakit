#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Embed the lines of a text file with Qwen3-Embedding-0.6B (bf16) on the NPU and compare with a llama.cpp server.
Usage: embed_texts.py MODEL_DIR TEXTS.txt [--backend npu|mock] [--ref-url http://127.0.0.1:8080]
MODEL_DIR is the output of prep_weights.py and holds tokenizer.json (the Qwen3 tokenizer). One text per line.
--ref-url: POST /v1/embeddings of `llama-server -m Qwen3-Embedding-0.6B-Q8_0.gguf --embedding --pooling last`; prints the cosine per text."""
import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen3_npu as Q  # noqa: E402

EOS = 151643                                              # <|endoftext|>, appended by llama.cpp for this model

ap = argparse.ArgumentParser(); ap.add_argument("model_dir"); ap.add_argument("texts"); ap.add_argument("--backend", default="npu", choices=["npu", "mock"]); ap.add_argument("--ref-url")
a = ap.parse_args()
texts = [t.rstrip("\n") for t in open(a.texts, encoding="utf8") if t.strip()]
tok = Tokenizer.from_file(os.path.join(a.model_dir, "tokenizer.json"))
seqs = [tok.encode(t, add_special_tokens=False).ids + [EOS] for t in texts]
eng = Q.Engine(a.model_dir, a.backend)
t0 = time.perf_counter(); V = eng.embed_batch(seqs); dt = time.perf_counter() - t0
print(f"{len(texts)} texts, {sum(map(len, seqs))} tokens, {dt:.2f} s")
if a.ref_url:
    r = urllib.request.Request(a.ref_url.rstrip("/") + "/v1/embeddings", json.dumps({"input": texts}).encode(), {"Content-Type": "application/json"})
    R = np.vstack([np.asarray(d["embedding"], np.float32) for d in sorted(json.load(urllib.request.urlopen(r, timeout=120))["data"], key=lambda d: d["index"])])
    R /= np.linalg.norm(R, axis=1, keepdims=True); cs = (V * R).sum(1)
    for t, c in zip(texts, cs): print(f"cos {c:.5f}  {t[:60]}")
    print(f"cos min {cs.min():.5f} mean {cs.mean():.5f}")
else:
    for t, v in zip(texts, V): print(np.round(v[:4], 4), t[:60])
