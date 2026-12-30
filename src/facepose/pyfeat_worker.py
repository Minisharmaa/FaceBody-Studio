"""
pyfeat_worker.py — runs Py-Feat on a list of face images and writes one CSV. Started by face_pose as a
separate program, inside Py-Feat's own Python environment (pyfeat_env), so Py-Feat's libraries never
mix with the app's (PyTorch for ViTPose, MediaPipe, ...).

    python pyfeat_worker.py --list images.txt --out results.csv [--batch 8] [--device auto|cpu|cuda]

Prints "PROGRESS <done> <total>" after each batch and "DEVICE <name>" once, for the app to read.
This file must not import anything from face_pose.
"""
from __future__ import annotations

import argparse
import sys
import types


def _torchcodec_standin():
    """Py-Feat imports torchcodec at start-up but uses it only to read video files. face_pose gives it
    images, so when torchcodec cannot load (on Windows it needs FFmpeg) a stand-in is used instead."""
    try:
        import torchcodec.decoders  # noqa: F401
        return False
    except Exception:
        tc, dec = types.ModuleType("torchcodec"), types.ModuleType("torchcodec.decoders")

        class VideoDecoder:                       # never used: face_pose passes images only
            def __init__(self, *a, **k):
                raise RuntimeError("Video input is not used by face_pose (torchcodec stand-in).")

        dec.VideoDecoder, tc.decoders = VideoDecoder, dec
        sys.modules["torchcodec"], sys.modules["torchcodec.decoders"] = tc, dec
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    standin = _torchcodec_standin()
    import pandas as pd
    import torch
    from feat import Detectorv1
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    name = torch.cuda.get_device_name(0) if device == "cuda" else "processor"
    print(f"DEVICE {device} {name}" + (" (torchcodec stand-in)" if standin else ""), flush=True)
    det = Detectorv1(au_model="xgb", emotion_model="resmasknet", identity_model=None, gaze_model=None,
                     device=device)            # identity and gaze are not used by face_pose
    paths = [p for p in open(a.list, encoding="utf-8").read().splitlines() if p.strip()]
    step, first = max(1, a.batch) * 2, True
    print(f"PROGRESS 0 {len(paths)}", flush=True)
    for b in range(0, len(paths), step):
        part = pd.DataFrame(det.detect(paths[b:b + step], data_type="image", batch_size=a.batch, progress_bar=False))
        part.to_csv(a.out, index=False, mode="w" if first else "a", header=first)   # kept if the run is stopped
        first = False
        print(f"PROGRESS {min(b + step, len(paths))} {len(paths)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
