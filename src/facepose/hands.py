"""
hands.py — MediaPipe Hand Landmarker (21 points per hand) as an optional addition to the body points.

Runs on the whole frame at the analysed frames (small hands in wide shots may be missed). Each hand found is given to the tracked person and side whose body wrist
(MediaPipe points 15 = left, 16 = right) is nearest, so who is who still comes from the body tracking.
MediaPipe's own left/right label is not used (it assumes a mirrored selfie view).

Writes hands_<person>.csv: frame, time_s, then for left and right: <side>_found, <side>_score and
<side>_h<j>_x / _y in video pixels for the 21 points (0 wrist, 1-4 thumb, 5-8 index, 9-12 middle,
13-16 ring, 17-20 little finger). Sources: docs/references.md (Zhang et al., 2020).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .layout import as_dir, wpath

N_POINTS = 21
SIDES = (("left", 15), ("right", 16))          # body wrist point for each side (person's own side)
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19),
                    (19, 20)]
MAX_DIST = 0.6        # a hand's wrist must be within 0.6 x the person's shoulder width of their body wrist


def model_path(models_dir):
    return Path(models_dir) / "hand_landmarker.task"


def available(models_dir):
    p = model_path(models_dir)
    return (True, "") if p.exists() else (False, f"MediaPipe's hand model is missing ({p}).")


def _body(out_dir, labels):
    """Per person: frames, body wrists (N, 2, 2) and shoulder width (N,) from the tracked body points."""
    from .body_models import tracking_points
    out = {}
    for lab in labels:
        p = pd.read_csv(tracking_points(out_dir, lab))      # MediaPipe tracking points, as the docstring says
        wr = np.stack([p[[f"k{k}_x", f"k{k}_y"]].to_numpy(float) for _, k in SIDES], axis=1)
        sho = np.hypot(p.k11_x - p.k12_x, p.k11_y - p.k12_y).to_numpy(float)
        typical = np.nanmedian(sho) if np.isfinite(sho).any() else np.nan
        sho = np.where(np.isfinite(sho) & (sho > 0.3 * typical), sho, typical)     # side-on: use typical width
        out[lab] = (p.frame.to_numpy(), p.time_s.to_numpy(), wr, sho, p.detected.to_numpy())
    return out


def assign(hands, bodies, i):
    """hands: list of (wrist_xy, points, score). Greedy nearest match of hands to (person, side) slots."""
    pairs = []
    for h, (wxy, _, _) in enumerate(hands):
        for lab, (_, _, wr, sho, det) in bodies.items():
            if not det[i] or not np.isfinite(sho[i]):
                continue
            for s, (side, _) in enumerate(SIDES):
                if np.isfinite(wr[i, s]).all():
                    d = float(np.hypot(*(wxy - wr[i, s])))
                    if d <= MAX_DIST * sho[i]:
                        pairs.append((d, h, lab, side))
    taken_h, taken_slot, got = set(), set(), {}
    for d, h, lab, side in sorted(pairs):
        if h in taken_h or (lab, side) in taken_slot:
            continue
        taken_h.add(h)
        taken_slot.add((lab, side))
        got[(lab, side)] = hands[h]
    return got


def run_hands(video, out_dir, labels, models_dir, progress=lambda f, m="": None, should_stop=lambda: False):
    """Find hands at every analysed frame and write hands_<person>.csv. Returns {person: {side: % found}}."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    out_dir = as_dir(out_dir)
    bodies = _body(out_dir, labels)
    frames, times = bodies[labels[0]][0], bodies[labels[0]][1]
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model_path(models_dir))),
        running_mode=vision.RunningMode.VIDEO, num_hands=2 * len(labels),
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
    cols = {lab: {f"{s}_{c}": np.full(len(frames), np.nan) for s, _ in SIDES
                  for c in ["found", "score"] + [f"h{j}_{a}" for j in range(N_POINTS) for a in "xy"]}
            for lab in labels}
    cap = cv2.VideoCapture(str(video))
    want = {int(f): i for i, f in enumerate(frames)}
    last, pos, done = int(frames.max()), 0, 0
    try:
        while pos <= last:
            ok, bgr = cap.read()
            if not ok:
                break
            i = want.get(pos)
            pos += 1
            if i is None:
                continue
            if should_stop():
                return None
            H, W = bgr.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            res = det.detect_for_video(img, int(round(times[i] * 1000)))
            hands = []
            for lm, hd in zip(res.hand_landmarks, res.handedness):
                pts = np.array([[p.x * W, p.y * H] for p in lm], float)
                hands.append((pts[0], pts, float(hd[0].score) if hd else np.nan))
            for (lab, side), (_, pts, score) in assign(hands, bodies, i).items():
                c = cols[lab]
                c[f"{side}_found"][i], c[f"{side}_score"][i] = 1, score
                for j in range(N_POINTS):
                    c[f"{side}_h{j}_x"][i], c[f"{side}_h{j}_y"][i] = pts[j]
            done += 1
            if done % 25 == 0:
                progress(done / len(frames), f"Hands: frame {done:,} of {len(frames):,}")
    finally:
        cap.release()
        det.close()
    found = {}
    for lab in labels:
        t = pd.DataFrame({"frame": frames, "time_s": times, **cols[lab]})
        for s, _ in SIDES:
            t[f"{s}_found"] = t[f"{s}_found"].fillna(0).astype(int)
        t.round(2).to_csv(wpath(out_dir, f"hands_{lab}.csv"), index=False)
        found[lab] = {s: round(100 * float(t[f"{s}_found"].mean()), 1) for s, _ in SIDES}
    return found


def finger_movement(h, side, dt, unit):
    """Movement of the fingers within the hand: mean frame-to-frame speed of points 1-20 after taking away
    the wrist's own movement, in the same body-size unit per second. Empty when the hand was not found."""
    ok = h[f"{side}_found"] == 1
    wx, wy = h[f"{side}_h0_x"].where(ok), h[f"{side}_h0_y"].where(ok)
    sp = []
    for j in range(1, N_POINTS):
        rx, ry = h[f"{side}_h{j}_x"].where(ok) - wx, h[f"{side}_h{j}_y"].where(ok) - wy
        sp.append(np.hypot(rx.diff(), ry.diff()) / dt / unit)
    return pd.concat(sp, axis=1).mean(axis=1)
