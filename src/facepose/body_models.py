"""
body_models.py — body points from OpenPose or ViTPose, as alternatives to MediaPipe's.

Who is who always comes from the MediaPipe tracking (method G). The chosen body model then gives the body
points for each tracked person:
  OpenPose (BODY_25)  runs OpenPoseDemo.exe on the video (bottom-up: finds every person) and each person it
                      finds is matched to our tracked person with the nearest body.
  ViTPose-Base        is given each tracked person's box (top-down) and finds that person's joints.
Their points are written in MediaPipe's 33-point layout (points a model does not have stay empty), so the
skeleton drawing, movement measures and quality checks work the same for every model. The model's own
output is also kept: pose_<person>_<model>_raw.csv. MediaPipe's points are kept as pose_<person>_mediapipe.csv.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .layout import as_dir, wpath

import numpy as np
import pandas as pd

# model point index -> MediaPipe index
COCO17_TO_MP = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24,
                13: 25, 14: 26, 15: 27, 16: 28}
BODY25_TO_MP = {0: 0, 15: 5, 16: 2, 17: 8, 18: 7, 2: 12, 5: 11, 3: 14, 6: 13, 4: 16, 7: 15, 9: 24, 12: 23,
                10: 26, 13: 25, 11: 28, 14: 27, 24: 30, 21: 29, 19: 31, 22: 32}
# BODY_25 order: 0 nose 1 neck 2 Rsho 3 Relb 4 Rwri 5 Lsho 6 Lelb 7 Lwri 8 MidHip 9 Rhip 10 Rknee 11 Rank 12 Lhip
# 13 Lknee 14 Lank 15 Reye 16 Leye 17 Rear 18 Lear 19 LBigToe 20 LSmallToe 21 LHeel 22 RBigToe 23 RSmallToe 24 RHeel
# MediaPipe: 2 left eye, 5 right eye, 7 left ear, 8 right ear, 11/12 shoulders L/R ... 29/30 heels L/R, 31/32 toes L/R
MATCH_MP = [0, 11, 12, 23, 24, 13, 14, 15, 16]      # points used to match a detected person to a tracked one
# OpenPose and ViTPose confidences are not MediaPipe visibilities: a confidence of 0.3 is the usual cut-off
# for a usable point, so the "visibility" written is confidence / 0.6 (0.3 -> 0.5, MediaPipe's cut-off).
# The model's own confidences are in the _raw files.
CONF_SCALE = 0.6
BODY_MODELS = {"mediapipe": "MediaPipe", "openpose": "OpenPose (BODY_25)", "vitpose": "ViTPose-Base"}
VITPOSE_ID = "usyd-community/vitpose-base-simple"


def app_root():
    return Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ availability
def find_openpose(roots=None, max_depth=4):
    roots = roots or [app_root(), app_root().parent]
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for depth in range(max_depth + 1):
            hits = [h for h in sorted(root.glob("/".join(["*"] * depth + ["OpenPoseDemo.exe"]))) if h.is_file()]
            if hits:
                return str(hits[0])
    return ""


def openpose_root(exe):
    """OpenPose must be run from its own folder (the one holding 'models')."""
    p = Path(exe).parent
    for cand in (p, p.parent, p.parent.parent):
        if (cand / "models" / "pose").is_dir():
            return cand
    return p.parent


def available(key):
    """(ok, reason) for a body model."""
    if key == "mediapipe":
        return True, ""
    if key == "openpose":
        exe = find_openpose()
        if not exe:
            return False, ("OpenPose was not found. Download the Windows GPU version and put its folder inside "
                           "the FaceBody Studio folder.")
        m = openpose_root(exe) / "models" / "pose" / "body_25" / "pose_iter_584000.caffemodel"
        if not m.exists():
            return False, f"OpenPose's BODY_25 model is missing ({m})."
        return True, ""
    if key == "vitpose":
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False, ("ViTPose is not installed yet. To add it, open the add-ons folder inside the FaceBody "
                           "Studio folder and double-click 'Add ViTPose' (needs internet, about 3 GB).")
        if not (app_root() / "models" / "vitpose").is_dir():
            return False, ("The ViTPose model has not been downloaded yet (models\\vitpose). Double-click 'Add ViTPose' "
                           "in the add-ons folder to download it.")
        return True, ""
    return False, f"Unknown body model {key}"


# ------------------------------------------------------------------ helpers
def tracking_points(out_dir, lab):
    """The person's MediaPipe tracking points (who is where), never another body model's points. In the results
    layout this is the tracking folder's body_tracking_<person>.csv: 'pose_<person>.csv' would give an earlier
    run's chosen-model points when a run is repeated with the same settings (fixed 24 Nov 2026). Older single-
    folder results keep pose_<person>.csv."""
    from .layout import RunDir
    d = as_dir(out_dir)
    return d / (f"pose_{lab}_mediapipe.csv" if isinstance(d, RunDir) and d.tracking is not None else f"pose_{lab}.csv")


def _pose_frames(out_dir, labels):
    """Our tracked (MediaPipe) points per person: frame list and (N, 33, 4) arrays (x, y, z, vis)."""
    frames, kps = None, {}
    for lab in labels:
        p = pd.read_csv(tracking_points(out_dir, lab))
        frames = p.frame.to_numpy()
        a = np.full((len(p), 33, 4), np.nan)
        for i in range(33):
            for j, c in enumerate("xyz"):
                if f"k{i}_{c}" in p:
                    a[:, i, j] = p[f"k{i}_{c}"]
            if f"k{i}_vis" in p:
                a[:, i, 3] = p[f"k{i}_vis"]
        kps[lab] = a
    return frames, kps


def _to_mp(points, mapping):
    """(K, 3) model points (x, y, confidence) -> (33, 4) MediaPipe layout; missing points are NaN."""
    out = np.full((33, 4), np.nan)
    for src, dst in mapping.items():
        if src < len(points):
            x, y, c = points[src]
            if c > 0:
                out[dst] = (x, y, 0.0, min(1.0, c / CONF_SCALE))
    return out


def _match_cost(ours, theirs):
    """Mean distance between corresponding visible points, in pixels (inf when nothing to compare)."""
    d = [np.hypot(*(ours[i, :2] - theirs[i, :2])) for i in MATCH_MP
         if ours[i, 3] > 0.5 and theirs[i, 3] > 0.1 and np.isfinite(ours[i, 0]) and np.isfinite(theirs[i, 0])]
    return float(np.mean(d)) if len(d) >= 2 else np.inf


def _write(out_dir, lab, frames, times, arr, model):
    rows = {"frame": frames, "time_s": times}
    det = np.isfinite(arr[:, [11, 12, 23, 24], 0]).any(axis=1)
    rows["detected"] = det.astype(int)
    for i in range(33):
        rows[f"k{i}_x"], rows[f"k{i}_y"] = arr[:, i, 0], arr[:, i, 1]
        rows[f"k{i}_z"], rows[f"k{i}_vis"] = arr[:, i, 2], np.nan_to_num(arr[:, i, 3], nan=0.0)
    df = pd.DataFrame(rows)
    df.to_csv(as_dir(out_dir) / f"pose_{lab}_{model}.csv", index=False)
    return df


# ------------------------------------------------------------------ OpenPose
def run_openpose(video, out_dir, labels, analysed_step, max_frame=None, progress=lambda f, m="": None,
                 should_stop=lambda: False, keep_json=False):
    """Run OpenPose on every `analysed_step`-th frame and give each tracked person their OpenPose body."""
    exe = find_openpose()
    root = openpose_root(exe)
    out_dir = as_dir(out_dir)
    jd = out_dir / "openpose_json"
    if jd.exists():
        shutil.rmtree(jd)
    jd.mkdir(parents=True)
    frames, ours = _pose_frames(out_dir, labels)
    last = int(frames.max()) if max_frame is None else int(max_frame)
    args = [exe, "--video", str(Path(video).resolve()), "--write_json", str(jd), "--display", "0",
            "--render_pose", "0", "--model_pose", "BODY_25", "--frame_step", str(int(analysed_step)),
            "--frame_last", str(last), "--number_people_max", "6"]
    progress(0.0, "OpenPose: finding body points…")
    proc = subprocess.Popen(args, cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    import time
    while proc.poll() is None:
        n = len(list(jd.glob("*_keypoints.json")))
        progress(min(0.95, n / max(1, len(frames))), f"OpenPose: {n} of {len(frames)} frames")
        if should_stop():
            proc.terminate()
            break
        time.sleep(1.0)
    log = proc.stdout.read() if proc.stdout else ""
    files = sorted(jd.glob("*_keypoints.json"))
    if not files:
        raise RuntimeError("OpenPose produced no output. " + log[-500:])
    # the number in each file name is either the video frame or the output count: decide from the spacing
    import re
    nums = [int(re.search(r"_(\d+)_keypoints\.json$", f.name).group(1)) for f in files]
    spaced = len(nums) > 1 and int(analysed_step) > 1 and all((b - a) % int(analysed_step) == 0
                                                             for a, b in zip(nums, nums[1:]))
    found = {}
    for k, (num, f) in enumerate(zip(nums, files)):
        people = json.loads(f.read_text()).get("people", [])
        fr = num if (spaced or int(analysed_step) == 1) else k * int(analysed_step)
        found[fr] = [np.array(p["pose_keypoints_2d"]).reshape(-1, 3) for p in people]
    raw_rows = []
    res = {lab: np.full((len(frames), 33, 4), np.nan) for lab in labels}
    for r, fr in enumerate(frames):
        cands = [_to_mp(p, BODY25_TO_MP) for p in found.get(int(fr), [])]
        for ci, p in enumerate(found.get(int(fr), [])):
            raw_rows.append(dict(frame=int(fr), person_index=ci, **{f"p{i}_{c}": p[i, j] for i in range(25)
                                                                    for j, c in enumerate("xyc")}))
        if not cands:
            continue
        cost = np.array([[_match_cost(ours[lab][r], c) for c in cands] for lab in labels])
        from scipy.optimize import linear_sum_assignment
        big = np.where(np.isfinite(cost), cost, 1e9)
        for i, j in zip(*linear_sum_assignment(big)):
            if np.isfinite(cost[i, j]):
                res[labels[i]][r] = cands[j]
    times = pd.read_csv(tracking_points(out_dir, labels[0])).time_s.to_numpy()
    pd.DataFrame(raw_rows).to_csv(out_dir / "pose_openpose_raw.csv", index=False)
    out = {lab: _write(out_dir, lab, frames, times, res[lab], "openpose") for lab in labels}
    if not keep_json:
        shutil.rmtree(jd, ignore_errors=True)
    progress(1.0, "OpenPose done")
    return out


# ------------------------------------------------------------------ ViTPose
class ViTPose:
    def __init__(self, device=None):
        import torch
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        cache = app_root() / "models" / "vitpose"
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoProcessor.from_pretrained(VITPOSE_ID, cache_dir=str(cache))
        self.model = VitPoseForPoseEstimation.from_pretrained(VITPOSE_ID, cache_dir=str(cache)).to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()

    def __call__(self, rgb, boxes):
        """boxes: list of (x, y, w, h) -> list of (17, 3) arrays (x, y, score)."""
        if not boxes:
            return []
        inputs = self.proc(rgb, boxes=[boxes], return_tensors="pt").to(self.device)
        if self.device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with self.torch.no_grad():
            out = self.model(**inputs)
        out.heatmaps = out.heatmaps.float()          # half precision on the graphics card; post-processing needs float32
        res = self.proc.post_process_pose_estimation(out, boxes=[boxes])[0]
        return [np.column_stack([r["keypoints"].float().cpu().numpy(), r["scores"].float().cpu().numpy()])
                for r in res]


def _box(k, W, H, pad=0.15, last=None):
    vis = k[:, 3] > 0.3
    if vis.sum() < 3:
        return last
    x0, y0 = np.nanmin(k[vis, 0]), np.nanmin(k[vis, 1])
    x1, y1 = np.nanmax(k[vis, 0]), np.nanmax(k[vis, 1])
    w, h = x1 - x0, y1 - y0
    x0, y0 = max(0, x0 - pad * w), max(0, y0 - pad * h - 0.1 * h)     # a bit more room above the head
    x1, y1 = min(W, x1 + pad * w), min(H, y1 + pad * h)
    return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def run_vitpose(video, out_dir, labels, progress=lambda f, m="": None, should_stop=lambda: False, hold_s=1.0,
                max_s=None):
    """Top-down: each tracked person's box (from our tracking) goes to ViTPose. When a person was not
    tracked in a frame, their last box is used for up to hold_s seconds."""
    import cv2
    out_dir = as_dir(out_dir)
    frames, ours = _pose_frames(out_dir, labels)
    times = pd.read_csv(tracking_points(out_dir, labels[0])).time_s.to_numpy()
    model = ViTPose()
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    res = {lab: np.full((len(frames), 33, 4), np.nan) for lab in labels}
    raw = []
    last = {lab: (None, -1e9) for lab in labels}
    nxt = None
    for r, fr in enumerate(frames):
        if should_stop() or (max_s is not None and times[r] > max_s):
            break
        fr = int(fr)
        if nxt is not None and 0 <= fr - nxt <= 8:
            for _ in range(fr - nxt):
                cap.grab()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, bgr = cap.read()
        nxt = fr + 1 if ok else None
        if not ok:
            continue
        boxes, who = [], []
        for lab in labels:
            b = _box(ours[lab][r], W, H)
            if b is not None:
                last[lab] = (b, times[r])
            elif last[lab][0] is not None and times[r] - last[lab][1] <= hold_s:
                b = last[lab][0]
            if b is not None:
                boxes.append(b)
                who.append(lab)
        for lab, pts in zip(who, model(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), boxes)):
            res[lab][r] = _to_mp(pts, COCO17_TO_MP)
            raw.append(dict(frame=fr, person=lab, **{f"p{i}_{c}": pts[i, j] for i in range(17)
                                                     for j, c in enumerate("xyc")}))
        if r % 20 == 0:
            progress(r / len(frames), f"ViTPose: {r} of {len(frames)} frames")
    cap.release()
    pd.DataFrame(raw).to_csv(out_dir / "pose_vitpose_raw.csv", index=False)
    out = {lab: _write(out_dir, lab, frames, times, res[lab], "vitpose") for lab in labels}
    progress(1.0, "ViTPose done")
    return out


# Strict cut-offs (on the visibility column, 0-1) set by FaceBody Studio (not published values).
# They leave out more hidden joints that a model would otherwise make
# up, at the cost of some visible ones. OpenPose rarely makes joints up, so its cut-off stays at 0.5.
STRICT_VIS = {"mediapipe": 0.9, "openpose": 0.5, "vitpose": 1.0}     # ViTPose 1.0 = model confidence >= 0.6


def use_body_model(out_dir, labels, key, fps, strict=True):
    """Make the chosen model's points the ones every later step uses: pose_<person>.csv (MediaPipe's
    kept as pose_<person>_mediapipe.csv), then recompute the movement measures. strict = leave out points
    below the model's strict cut-off (their visibility is set to 0; the model's own files keep them)."""
    from .engine import compute_measures
    out_dir = as_dir(out_dir)
    cut = STRICT_VIS.get(key, 0.5) if strict else 0.0
    for lab in labels:
        mp_file, cur = out_dir / f"pose_{lab}_mediapipe.csv", wpath(out_dir, f"pose_{lab}.csv")
        if not mp_file.exists():
            shutil.copy(cur, mp_file)
        src = mp_file if key == "mediapipe" else out_dir / f"pose_{lab}_{key}.csv"
        new = pd.read_csv(src).copy()
        old = pd.read_csv(mp_file)
        if "id_margin" in old and "id_margin" not in new:
            new.insert(3, "id_margin", old.id_margin.values[:len(new)])
        if cut > 0:
            for i in range(33):
                c = f"k{i}_vis"
                if c in new:
                    new.loc[new[c] < cut - 1e-9, c] = 0.0
        new.to_csv(cur, index=False)
    return compute_measures(out_dir, labels, fps)


def body_key(summary):
    """The body model key used for a results folder."""
    name = str(summary.get("body_model", "MediaPipe"))
    return next((k for k, v in BODY_MODELS.items() if v == name), "mediapipe")
