#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Encode one 30 s log-mel window on the NPU and print the timing.

    python3 encode_window.py ARTIFACT_DIR [--mel mel.npy | --wav speech.wav | --synthetic] [--runs 3] [--out enc.npy]

--mel      float32 numpy file [80, 3000]: log-mel of 30 s, the Whisper feature extractor output of one window (80 mel bins)
--wav      16 kHz mono 16-bit wav; the first 30 s (zero-padded) go through transformers.WhisperFeatureExtractor (pip install transformers)
--synthetic  random-looking mel (timing only; the output is meaningless)
Prints per run: wall s, host CPU s (process time), the sections (frontend, layers, ...), and the sha256 of the output (two runs of one window
must print the same hash: the chain is deterministic). The first run is a warm-up. The program needs pyxrt and 3 free hardware contexts
(the chain uses 3 of the 6 contexts of the device, docs/toolchain.md, Limits).
"""
import argparse
import hashlib
import os
import statistics
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_wav(path):
    with wave.open(path, "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            sys.exit("wav must be 16 kHz, mono, 16-bit")
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    try:
        from transformers import WhisperFeatureExtractor
    except ImportError:
        sys.exit("--wav needs transformers (pip install transformers); or pass --mel")
    fe = WhisperFeatureExtractor(feature_size=80)
    return fe(a[:480000], sampling_rate=16000, return_tensors="np").input_features[0].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("artifact")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--mel")
    g.add_argument("--wav")
    g.add_argument("--synthetic", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mel:
        mel = np.load(a.mel).astype(np.float32)
    elif a.wav:
        mel = load_wav(a.wav)
    elif a.synthetic:
        mel = (np.random.default_rng(1).standard_normal((80, 3000)) * 0.5 - 0.3).astype(np.float32)
    else:
        sys.exit("give --mel, --wav or --synthetic")
    if mel.shape != (80, 3000):
        sys.exit(f"mel shape {mel.shape}, expected (80, 3000)")
    from whisper_encoder import WhisperEncoderNPU
    enc = WhisperEncoderNPU(a.artifact)
    walls, cpus = [], []
    for i in range(a.runs + 1):
        out = enc(mel)
        s = enc.stats
        tag = "warm-up" if i == 0 else f"run {i}"
        print(f"{tag}: wall {s['total_s']:.3f} s  host CPU {s['cpu_s']:.3f} s  frontend {s['frontend_s']:.3f} s  layers {s['layers_s']:.3f} s  "
              f"sha256 {hashlib.sha256(out.tobytes()).hexdigest()[:16]}")
        print("   wall ms:", {k: v for k, v in s["prof_ms"].items() if v})
        if i:
            walls.append(s["total_s"])
            cpus.append(s["cpu_s"])
    if walls:
        print(f"median of {len(walls)}: wall {statistics.median(walls):.3f} s, host CPU {statistics.median(cpus):.3f} s per window; output {out.shape} {out.dtype}")
    if a.out:
        np.save(a.out, out)


if __name__ == "__main__":
    main()
