"""
engine.py — analysis engine for the demo.

This is method G from prototypes/identity_test_v2.py (identity profiles, per-person
tracked windows, grey-out retry, recovery, faces kept only on their own head),
packaged as functions the interface can call:

    find_people(video, settings)              -> the frame used to label people
    analyse(video, labels, out_dir, settings) -> writes CSVs, returns a summary

Labels are given left-to-right as seen in the labelling frame.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .layout import RunDir, as_dir, wpath, write_index
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from scipy.optimize import linear_sum_assignment

VIS = 0.5
# body regions for movement time series, as MediaPipe point numbers (left/right = the person's own side).
# Arm and hand share the wrist. Points a body model does not have are skipped (ViTPose: hands = wrist only,
# legs = knee and ankle). See docs/references.md for where the approach comes from.
BODY_REGIONS = {
    "head": [0, 2, 5, 7, 8],                      # nose, eyes, ears
    "torso": [11, 12, 23, 24],                    # shoulders, hips
    "left_arm": [13, 15], "right_arm": [14, 16],  # elbow, wrist
    "left_hand": [15, 17, 19, 21], "right_hand": [16, 18, 20, 22],   # wrist, little finger, index, thumb
    "left_leg": [25, 27, 29, 31], "right_leg": [26, 28, 30, 32],     # knee, ankle, heel, toe
    "whole_body": [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                   29, 30, 31, 32],
}
REGION_NAMES = {"head": "Head", "torso": "Torso", "left_arm": "Left arm", "right_arm": "Right arm",
                "left_hand": "Left hand", "right_hand": "Right hand", "left_leg": "Left leg",
                "right_leg": "Right leg", "whole_body": "Whole body",
                "left_fingers": "Left fingers", "right_fingers": "Right fingers"}
HEAD = list(range(11))


# ----------------------------------------------------------------- settings
@dataclass
class Settings:
    face_model: str = "models/face_landmarker.task"
    pose_model: str = "models/pose_landmarker_full.task"   # full = balanced; heavy = accurate; lite = fast
    stride: int = 2                     # analyse every Nth frame (2 = 15 fps for a 30 fps video); used when rate is None
    rate: float | None = None           # frames analysed per second of video, the same for every video (overrides stride)
    max_seconds: float | None = None    # analyse only the first N seconds (None = whole video)
    profile_seconds: float = 4.0        # two-person time used to learn identity profiles
    recover_after: float = 1.0          # seconds missing before searching the full frame
    window_fraction: float = 0.55       # width of each person's window, as a share of frame width
    head_crop: bool = True              # second face search in an enlarged crop of each person's head
    au_method: str = "mediapipe"        # "mediapipe", "openface" or "pyfeat" (see au_methods.py)
    extra: dict = field(default_factory=dict)   # e.g. openface_exe, pyfeat_fps


# ------------------------------------------------------------------- models
def make_face(model: str, n: int, video: bool = True):
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_faces=n, output_face_blendshapes=True, output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.4, min_face_presence_confidence=0.4, min_tracking_confidence=0.4))


def make_pose(model: str, n: int, video: bool = True):
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_poses=n, min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4))


def _img(rgb):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))



HEAD_CROP = 256          # side (pixels) the head region is scaled to before the second face search


def head_crop_face(detector, rgb, k, other_heads):
    """Second face search, used when the window search found no face for this person: cut out a
    square around the person's own pose head, scale it to HEAD_CROP pixels and search there.
    This is what manual cropping per person did; it finds small (infant) and very close faces."""
    H, W = rgb.shape[:2]
    head = [i for i in HEAD if k[i, 3] > 0.3]
    if len(head) < 2:
        return None
    pts = k[head, :2]
    c = pts.mean(0)
    arm = body_size(k) or 0.0
    side = int(max(2.4 * np.ptp(pts, axis=0).max(), 1.4 * arm, 48))
    x0, y0 = int(round(c[0] - side / 2)), int(round(c[1] - side / 2))
    pad = [max(0, -y0), max(0, y0 + side - H), max(0, -x0), max(0, x0 + side - W)]
    crop = rgb[max(0, y0):min(H, y0 + side), max(0, x0):min(W, x0 + side)]
    if crop.size == 0:
        return None
    if any(pad):                                   # keep the head centred when it is at the frame edge
        crop = cv2.copyMakeBorder(crop, *pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    crop = cv2.resize(crop, (HEAD_CROP, HEAD_CROP), interpolation=cv2.INTER_CUBIC if side < HEAD_CROP else cv2.INTER_AREA)
    found = faces_from(detector.detect(_img(crop)), x0, side, side, y0=y0)
    best = None
    for f in found:
        d_own = np.linalg.norm(f["center"] - c)
        if d_own > 0.35 * side or any(np.linalg.norm(f["center"] - h) < d_own for h in other_heads):
            continue
        if best is None or d_own < best[0]:
            best = (d_own, f)
    if best is None:
        return None
    best[1]["src"] = "head_crop"
    return best[1]

def euler_from_matrix(m):
    """Head turn (yaw), up-down (pitch) and tilt (roll) in degrees from MediaPipe's face transformation matrix,
    in OpenFace's order R = Rx(pitch) . Ry(yaw) . Rz(roll). The order matters when the head is both turned and
    tilted; before 24 Nov 2026 the app used Rz . Ry . Rx, which leaked tilt into the turn (see upgrade.py)."""
    from .upgrade import xyz_angles
    yaw, pitch, roll = xyz_angles(np.asarray(m)[:3, :3])
    return float(yaw), float(pitch), float(roll)


def to_pose(k):
    vis = k[:, 3] > VIS
    torso = [i for i in (11, 12, 23, 24) if vis[i]]
    use = torso if len(torso) >= 2 else [i for i in range(33) if vis[i]]
    if not use:
        return None
    head_idx = [i for i in HEAD if vis[i]]
    vk = k[vis]
    return dict(kps=k, center=k[use, :2].mean(0), head=k[head_idx, :2].mean(0) if head_idx else None,
                bbox=(vk[:, 0].min(), vk[:, 1].min(), vk[:, 0].max(), vk[:, 1].max()))


def poses_from(result, x0, w, H):
    out = []
    for lm in result.pose_landmarks:
        k = np.array([[x0 + p.x * w, p.y * H, p.z, p.visibility] for p in lm])
        p = to_pose(k)
        if p is not None:
            out.append(p)
    return out


def faces_from(result, x0, w, H, y0=0.0):
    faces = []
    for i, lms in enumerate(result.face_landmarks):
        pts = np.array([[x0 + p.x * w, y0 + p.y * H, p.z * w] for p in lms])   # z in the same pixel units as x
        xmin, ymin, xmax, ymax = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
        bs = {c.category_name: c.score for c in result.face_blendshapes[i]} if result.face_blendshapes else {}
        yaw = pitch = roll = np.nan
        if result.facial_transformation_matrixes:
            yaw, pitch, roll = euler_from_matrix(result.facial_transformation_matrixes[i])
        faces.append(dict(center=np.array([(xmin + xmax) / 2, (ymin + ymax) / 2]), bbox=(xmin, ymin, xmax, ymax),
                          blend=bs, yaw=yaw, pitch=pitch, roll=roll, pts=pts))
    return faces


# --------------------------------------------------------- identity profile
def body_size(k):
    arms = [np.hypot(*(k[a, :2] - k[b, :2])) for a, b in ((11, 13), (12, 14)) if k[a, 3] > VIS and k[b, 3] > VIS]
    if arms:
        return float(np.mean(arms))
    if k[11, 3] > VIS and k[12, 3] > VIS:
        return 0.75 * float(np.hypot(*(k[11, :2] - k[12, :2])))
    return None


def shirt_hist(hsv, k):
    if k[11, 3] < VIS or k[12, 3] < VIS:
        return None
    x0, x1 = int(min(k[11, 0], k[12, 0])), int(max(k[11, 0], k[12, 0]))
    if x1 - x0 < 6:
        c = (x0 + x1) // 2
        x0, x1 = c - 6, c + 6
    y0 = int(max(k[11, 1], k[12, 1])) + 4
    h = max(8, int(0.6 * (x1 - x0)))
    H, W = hsv.shape[:2]
    patch = hsv[max(0, y0):min(H, y0 + h), max(0, x0):min(W, x1)]
    if patch.size < 50:
        return None
    hist = cv2.calcHist([patch], [0, 1], None, [12, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)
    return hist


class Profile:
    def __init__(self):
        self.sizes, self.hists, self.size, self.hist = [], [], None, None

    def add(self, size, hist):
        if size is not None:
            self.sizes.append(size)
        if hist is not None:
            self.hists.append(hist)

    def freeze(self):
        self.size = float(np.median(self.sizes)) if self.sizes else None
        self.hist = np.mean(self.hists, 0).astype(np.float32) if self.hists else None

    def cost(self, size, hist):
        c, n = 0.0, 0
        if hist is not None and self.hist is not None:
            c += cv2.compareHist(hist, self.hist, cv2.HISTCMP_BHATTACHARYYA)
            n += 1
        if size is not None and self.size:
            c += 1.0 * abs(np.log(size / self.size))
            n += 1
        return c if n else None

    def drift(self, size, rate=0.02):
        if size is not None and self.size:
            self.size = (1 - rate) * self.size + rate * size


def identity_costs(pose, hsv, profiles, labels):
    s, h = body_size(pose["kps"]), shirt_hist(hsv, pose["kps"])
    return {l: profiles[l].cost(s, h) for l in labels}, s


# ------------------------------------------------------------ output rows
BLEND_NAMES = None


def face_row(fidx, t, f):
    r = dict(frame=fidx, time_s=round(t, 3), detected=0)
    if f is None:
        return r
    x0, y0, x1, y1 = f["bbox"]
    r.update(detected=1, source=f.get("src", "window"), cx=f["center"][0], cy=f["center"][1], w=x1 - x0, h=y1 - y0,
             yaw=f["yaw"], pitch=f["pitch"], roll=f["roll"])
    r.update({f"bs_{k}": v for k, v in f["blend"].items()})
    return r


def pose_row(fidx, t, p, margin=np.nan):
    r = dict(frame=fidx, time_s=round(t, 3), detected=0, id_margin=np.nan)
    if p is None:
        return r
    r.update(detected=1, id_margin=round(float(margin), 4) if margin == margin else np.nan)
    for i, (x, y, z, v) in enumerate(p["kps"]):
        r.update({f"k{i}_x": x, f"k{i}_y": y, f"k{i}_z": z, f"k{i}_vis": v})
    return r


# --------------------------------------------------------------- open video
def video_info(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    info["duration_s"] = info["frames"] / info["fps"]
    cap.release()
    return info


def find_people(video, settings: Settings, search_seconds: float = 20.0, n: int = 2):
    """First frame in which n people (1 or 2) are visible: what the user labels. With one person, the
    largest body in view is taken."""
    info = video_info(video)
    cap = cv2.VideoCapture(str(video))
    pose = make_pose(settings.pose_model, 2, video=False)
    try:
        for fidx in range(0, min(info["frames"], int(search_seconds * info["fps"])), max(1, int(round(info["fps"] / settings.rate)) if settings.rate else settings.stride) * 3):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, bgr = cap.read()
            if not ok:
                break
            people = poses_from(pose.detect(_img(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))), 0, info["width"], info["height"])
            if len(people) >= n:
                people = _pick(people, n)
                return dict(frame=fidx, image=bgr, people=people, info=info)
        return None
    finally:
        pose.close()
        cap.release()


def _pick(poses, n):
    """The n people to follow: one person = the largest body; two = the two largest, left to right."""
    if len(poses) > n:
        poses = sorted(poses, key=lambda p: -(body_size(p["kps"]) or 0))[:n]
    return sorted(poses, key=lambda p: p["center"][0])


# ------------------------------------------------------------------ analyse
def analyse(video, labels, out_dir, settings: Settings,
            progress: Callable[[float, str], None] = lambda f, m: None,
            should_stop: Callable[[], bool] = lambda: False,
            preview: Callable | None = None, preview_interval_s: float = 0.2):
    """Run method G on a video. labels = [left person's name, right person's name].
    preview(image) is called with a drawn frame a few times per second, if given."""
    from .overlay import draw_people, live_people
    last_preview = 0.0
    video = Path(video)
    info = video_info(video)
    fps, W, H = info["fps"], info["width"], info["height"]
    face_on = modules(settings)["face"]
    eff = fps / settings.rate if settings.rate else float(max(1, settings.stride))   # video frames per analysed frame
    eff = max(1.0, eff)
    step = max(1, int(round(eff)))
    last = info["frames"] if not settings.max_seconds else min(info["frames"], int(settings.max_seconds * fps))
    wanted = set(np.round(np.arange(0, last, eff)).astype(int).tolist())          # frames chosen by time
    out = as_dir(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))

    # 1. learn identity profiles (left person = labels[0])
    progress(0.0, "Learning who is who…")
    # Image mode: every frame is searched afresh. In video mode MediaPipe keeps tracking the first
    # person it found and can miss the second one for the whole clip.
    full_face, full_pose = make_face(settings.face_model, 2), make_pose(settings.pose_model, 2, video=False)
    profiles = {l: Profile() for l in labels}
    start_cx, n_pairs, first_pair = {}, 0, None
    need = int(settings.profile_seconds * fps / eff)
    for fidx in sorted(f for f in wanted if f < min(last, int(20 * fps))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        if not ok:
            break
        pr = full_pose.detect(_img(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        poses = poses_from(pr, 0, W, H)
        if len(poses) < len(labels):
            continue
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        for l, p in zip(labels, _pick(poses, len(labels))):
            profiles[l].add(body_size(p["kps"]), shirt_hist(hsv, p["kps"]))
            start_cx[l] = float(p["center"][0])
        first_pair = fidx if first_pair is None else first_pair
        n_pairs += 1
        if n_pairs >= need:
            break
    full_face.close(); full_pose.close()
    if n_pairs == 0:
        raise RuntimeError("Could not find " + ("the person" if len(labels) == 1 else "two people")
                           + " in the first 20 seconds of the video.")
    for p in profiles.values():
        p.freeze()

    # 2. main pass
    full_pose = make_pose(settings.pose_model, 2, video=False)     # full-frame search when someone is lost
    win_pose = {l: make_pose(settings.pose_model, 1) for l in labels}
    win_face = {l: make_face(settings.face_model, 2) for l in labels}
    retry_pose = make_pose(settings.pose_model, 1, video=False)
    crop_face = make_face(settings.face_model, 1, video=False) if settings.head_crop else None
    ww = W if len(labels) == 1 else int(settings.window_fraction * W)     # one person: the whole frame
    cx = dict(start_cx)
    missing = {l: 0 for l in labels}
    recover_n = max(1, int(settings.recover_after * fps / eff))

    def window(l):
        x0 = max(0, min(W - ww, int(round(cx[l] - ww / 2))))
        return x0, x0 + ww

    rows = {(k, l): [] for k in ("face", "pose") for l in labels}
    meshes = {l: [] for l in labels}           # 478 face points per analysed frame (NaN when no face)
    no_mesh = np.full((478, 3), np.nan, np.float32)
    flagged = []
    events = {"head_crop_faces": 0, "masked_retry_ok": 0, "window_rejected": 0, "recovered": 0, "pair_corrected": 0, "recovery_failed": 0}
    t0 = time.time()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fidx, stopped = -1, False
    while True:
        ok, bgr = cap.read()
        fidx += 1
        if not ok or fidx >= last:
            break
        if fidx not in wanted:
            continue
        if should_stop():
            stopped = True
            break
        t, ts = fidx / fps, int(fidx * 1000 / fps)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        flags, bodies, margins, raw, rejected = [], {}, {}, {}, []

        for l in labels:
            x0, x1 = window(l)
            ps = poses_from(win_pose[l].detect_for_video(_img(rgb[:, x0:x1]), ts), x0, x1 - x0, H)
            if ps:
                raw[l] = ps[0]

        def judge(l, pose):
            costs, size = identity_costs(pose, hsv, profiles, labels)
            others = [o for o in labels if o != l]
            if not others:                                   # one person: nobody to confuse them with
                return True, np.nan, size
            other = others[0]
            if costs[l] is None or costs[other] is None:
                return abs(pose["center"][0] - cx[l]) < 0.10 * W, np.nan, size
            margin = costs[other] - costs[l]
            continuous = abs(pose["center"][0] - cx[l]) < 0.08 * W
            return (margin > 0 or (continuous and margin > -0.15)), margin, size

        if len(raw) == 2:
            a, b = labels
            if np.linalg.norm(raw[a]["center"] - raw[b]["center"]) < 0.06 * W:
                ca, _ = identity_costs(raw[a], hsv, profiles, labels)
                if None not in (ca[a], ca[b]):
                    loser = b if ca[a] < ca[b] else a
                    rejected.append((loser, raw.pop(loser)))
        for l in labels:
            pose = raw.get(l)
            if pose is None:
                continue
            ok_, m, size = judge(l, pose)
            if ok_:
                pose["_size"] = size
                bodies[l], margins[l] = pose, m
            else:
                rejected.append((l, pose))
        for l, caught in rejected:
            x0, x1 = window(l)
            crop = rgb[:, x0:x1].copy()
            kc = caught["kps"]
            core = [i for i in list(range(13)) + [23, 24] if kc[i, 3] > 0.3] or [i for i in range(33) if kc[i, 3] > 0.3]
            pad = 0.04 * W
            mx0, mx1 = int(max(x0, kc[core, 0].min() - pad)) - x0, int(min(x1, kc[core, 0].max() + pad)) - x0
            my0, my1 = int(max(0, kc[core, 1].min() - pad)), int(min(H, kc[core, 1].max() + pad))
            if mx1 > mx0:
                crop[my0:my1, mx0:mx1] = 128
            ps = poses_from(retry_pose.detect(_img(crop)), x0, x1 - x0, H)
            if ps:
                ok_, m, size = judge(l, ps[0])
                if ok_:
                    ps[0]["_size"] = size
                    bodies[l], margins[l] = ps[0], m
                    events["masked_retry_ok"] += 1
                    continue
            flags.append(f"{l}: window found the other person")
            events["window_rejected"] += 1

        if len(bodies) == 2:
            a, b = labels
            if np.linalg.norm(bodies[a]["center"] - bodies[b]["center"]) < 0.06 * W:
                drop = a if (margins.get(a) or 0) < (margins.get(b) or 0) else b
                bodies.pop(drop)
                flags.append(f"{drop}: same body as other window")
        if len(bodies) == 2:
            a, b = labels
            ca, _ = identity_costs(bodies[a], hsv, profiles, labels)
            cb, _ = identity_costs(bodies[b], hsv, profiles, labels)
            if None not in (ca[a], ca[b], cb[a], cb[b]) and ca[b] + cb[a] + 0.10 < ca[a] + cb[b]:
                bodies[a], bodies[b] = bodies[b], bodies[a]
                flags.append("labels corrected by profiles")
                events["pair_corrected"] += 1

        for l in labels:
            if l in bodies:
                cx[l] = 0.6 * cx[l] + 0.4 * float(bodies[l]["center"][0])
                missing[l] = 0
                if not np.isnan(margins.get(l, np.nan)) and margins[l] > 0.3:
                    profiles[l].drift(bodies[l].get("_size"))
            else:
                missing[l] += 1

        lost = [l for l in labels if missing[l] >= recover_n]
        if lost:
            cands = [p for p in poses_from(full_pose.detect(_img(rgb)), 0, W, H)
                     if not any(np.linalg.norm(p["center"] - bodies[o]["center"]) < 0.08 * W for o in bodies)]
            if cands:
                cost = np.full((len(lost), len(cands)), 9.0)
                for i, l in enumerate(lost):
                    other = next((o for o in labels if o != l), None)
                    for j, cd in enumerate(cands):
                        cs, _ = identity_costs(cd, hsv, profiles, labels)
                        if cs[l] is not None and (other is None or (cs[other] is not None and cs[l] < cs[other])):
                            cost[i, j] = cs[l]
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < 9.0:
                        cx[lost[i]] = float(cands[j]["center"][0])
                        missing[lost[i]] = 0
                        flags.append(f"{lost[i]}: recovered from full frame")
                        events["recovered"] += 1
            for l in lost:
                if missing[l] >= recover_n and missing[l] % recover_n == 0:
                    events["recovery_failed"] += 1

        faces = {}
        for l, b in bodies.items():
            if not face_on or b.get("head") is None:      # face analysis switched off: tracking only
                continue
            x0, x1 = window(l)
            ff = faces_from(win_face[l].detect_for_video(_img(rgb[:, x0:x1]), ts), x0, x1 - x0, H)
            other_heads = [bodies[o]["head"] for o in bodies if o != l and bodies[o].get("head") is not None]
            best = None
            for f in ff:
                d_own = np.linalg.norm(f["center"] - b["head"])
                limit = max(0.12 * W, 0.8 * (body_size(b["kps"]) or 0))      # close people have big faces
                if any(np.linalg.norm(f["center"] - h) < d_own for h in other_heads) or d_own > limit:
                    continue
                if best is None or d_own < best[0]:
                    best = (d_own, f)
            if best:
                faces[l] = best[1]
            elif crop_face is not None:
                f = head_crop_face(crop_face, rgb, b["kps"], other_heads)
                if f is not None:
                    faces[l] = f
                    events["head_crop_faces"] += 1

        for l in labels:
            f = faces.get(l)
            meshes[l].append(f["pts"][:478].astype(np.float32) if f is not None and len(f["pts"]) >= 478 else no_mesh)
            rows[("face", l)].append(face_row(fidx, t, faces.get(l)))
            rows[("pose", l)].append(pose_row(fidx, t, bodies.get(l), margins.get(l, np.nan)))
        if flags:
            flagged.append(dict(frame=fidx, time_s=round(t, 2), flags="; ".join(flags)))
        if preview is not None and time.time() - last_preview >= preview_interval_s:
            preview(draw_people(bgr.copy(), live_people(labels, bodies, faces), "; ".join(flags), t,
                                show=settings.extra.get("show"), colours=settings.extra.get("colours")))
            last_preview = time.time()
        done = (fidx + 1) / last
        el = time.time() - t0
        progress(done, f"Analysing {t:5.1f} s of {last / fps:.1f} s — about {el / max(done, 1e-6) - el:,.0f} s left")

    for m in list(win_pose.values()) + list(win_face.values()) + [full_pose, retry_pose] + ([crop_face] if crop_face else []):
        m.close()
    cap.release()

    for (kind, l), r in rows.items():
        t = pd.DataFrame(r)
        if kind == "face":                        # a face never found (or a run stopped early) still gets every column
            for c in ("cx", "cy", "w", "h", "yaw", "pitch", "roll"):
                if c not in t:
                    t[c] = np.nan
        t.to_csv(out / f"{kind}_{l}.csv", index=False)
    for l in labels:      # face mesh: x, y in pixels and MediaPipe's depth z (pixel units), float32 (float16 rounded large pixel values to 1 px), compressed
        np.savez_compressed(out / f"facemesh_{l}.npz", frames=np.array([r["frame"] for r in rows[("face", l)]]),
                            points=np.stack(meshes[l]).astype(np.float32) if meshes[l] else np.zeros((0, 478, 3)))
    pd.DataFrame(flagged, columns=["frame", "time_s", "flags"]).to_csv(out / "flagged_frames.csv", index=False)
    measures = compute_measures(out, labels, fps)
    summary = dict(
        video=video.name, labels=labels, fps=fps, width=W, height=H, stride=step,
        analysed_per_second=round(fps / eff, 2),
        analysed_seconds=round(min(last, info["frames"]) / fps, 1), frames_analysed=len(rows[("pose", labels[0])]),
        stopped_early=stopped, runtime_s=round(time.time() - t0, 1), events=events, flagged_frames=len(flagged),
        profiles={l: dict(upper_arm_px=round(p.size, 1) if p.size else None) for l, p in profiles.items()},
        coverage={l: dict(body_pct=round(100 * pd.DataFrame(rows[("pose", l)]).detected.mean(), 1),
                          face_pct=round(100 * pd.DataFrame(rows[("face", l)]).detected.mean(), 1)) for l in labels},
        measures=measures, settings=asdict(settings),
        note="Facial values are MediaPipe blendshapes (0-1), not validated FACS action units.",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    progress(1.0, "Done")
    return summary


# ----------------------------------------------------------------- measures
def body_unit(out, lab, p):
    """The person's body-size unit (pixels) for movement values, the same whichever body model gave the points:
    measured on the MediaPipe tracking points (not cut by the strict body-point option). Typical upper-arm
    length; when the elbows are hardly ever seen, typical torso length (shoulder centre to hip centre, which
    does not shrink side-on); shoulder width only as the last resort (head-and-shoulders views).
    Movement values do not affect synchrony (correlations are unit-free); the unit matters for amounts."""
    src = p
    try:
        t = pd.read_csv(as_dir(out) / f"pose_{lab}_mediapipe.csv")      # tracking points (new layout: tracking folder)
        if len(t) == len(p) and "k11_x" in t:
            src = t
    except (OSError, ValueError):
        pass
    v = lambda i: src[f"k{i}_vis"] > VIS                                   # noqa: E731
    dist = lambda a, b: np.hypot(src[f"k{a}_x"] - src[f"k{b}_x"], src[f"k{a}_y"] - src[f"k{b}_y"])   # noqa: E731
    arm = pd.concat([dist(a, b).where(v(a) & v(b)) for a, b in ((11, 13), (12, 14))]).dropna()
    ok4 = v(11) & v(12) & v(23) & v(24)
    torso = np.hypot((src.k11_x + src.k12_x - src.k23_x - src.k24_x) / 2,
                     (src.k11_y + src.k12_y - src.k23_y - src.k24_y) / 2).where(ok4).dropna() if "k23_x" in src \
        else pd.Series(dtype=float)
    sho = dist(11, 12).where(v(11) & v(12)).dropna()
    info = {"frames_with_upper_arm": int(len(arm)), "frames_with_torso": int(len(torso)),
            "frames_with_shoulders": int(len(sho)), "from": "tracking points" if src is not p else "body points"}
    if len(arm) >= 10:
        return float(np.median(arm)), "upper-arm length", info
    if len(torso) >= 10:
        return float(np.median(torso)), "torso length", info
    if len(sho) >= 10:
        return float(np.median(sho)), "shoulder width", info
    return np.nan, "none (arms, torso and shoulders not seen)", info


def compute_measures(out, labels, fps):
    """Per-person time series used by the interface plots, saved as measures_<label>.csv."""
    avail = {}
    for l in labels:
        f = pd.read_csv(as_dir(out) / f"face_{l}.csv")
        p = pd.read_csv(as_dir(out) / f"pose_{l}.csv")
        m = pd.DataFrame({"frame": f.frame, "time_s": f.time_s})
        bs = lambda *names: f[[f"bs_{n}" for n in names]].mean(axis=1) if all(f"bs_{n}" in f for n in names) else np.nan
        m["smile"] = bs("mouthSmileLeft", "mouthSmileRight")
        m["mouth_open"] = bs("jawOpen")
        m["brow_raise"] = bs("browInnerUp")
        m["eye_blink"] = bs("eyeBlinkLeft", "eyeBlinkRight")
        for c in ("yaw", "pitch", "roll"):
            m[f"head_{c}"] = f[c] if c in f else np.nan
        # movement: speed of torso and wrists in upper-arm lengths per second. The person's typical
        # upper-arm length over the clip is a steady body-size unit (shoulder width shrinks side-on).
        if "k11_x" in p:
            unit, unit_name, unit_info = body_unit(out, l, p)
            (as_dir(out) / f"movement_unit_{l}.json").write_text(json.dumps(
                {"unit": unit_name, "unit_px": None if unit != unit else round(unit, 1), **unit_info}))
            dt = p.time_s.diff()

            def speed(i):
                ok = p[f"k{i}_vis"] > VIS
                return np.hypot(p[f"k{i}_x"].where(ok).diff(), p[f"k{i}_y"].where(ok).diff()) / dt / unit

            torso = (speed(11) + speed(12)) / 2
            wrists = pd.concat([speed(15), speed(16)], axis=1).mean(axis=1)
            # a 7-sample median removes one-frame wrist jumps (tracking noise)
            m["torso_speed"] = torso.rolling(7, min_periods=1, center=True).median()
            m["hand_speed"] = wrists.rolling(7, min_periods=1, center=True).median()
            m.attrs["size_unit_px"] = unit
            # movement per body region: mean frame-to-frame speed of the region's points that were seen in
            # both frames, same unit. Median over about 0.2 s (at least 3 samples) removes one-frame jumps.
            # A frame where none of a region's points was seen stays empty ("not seen" is not "still").
            rate = 1.0 / float(np.nanmedian(dt)) if dt.notna().any() and np.nanmedian(dt) > 0 else 30.0
            win = max(3, int(round(0.2 * rate)) | 1)
            speeds = {i: speed(i) for i in range(33) if f"k{i}_x" in p}
            hf = as_dir(out) / f"hands_{l}.csv"
            if hf.exists() and np.isfinite(unit):
                from .hands import finger_movement
                h = pd.read_csv(hf)
                if len(h) == len(p):
                    for side in ("left", "right"):
                        raw = finger_movement(h, side, dt, unit)
                        m[f"move_{side}_fingers"] = (raw.rolling(win, min_periods=1, center=True).median()
                                                     .where(raw.notna()).round(4))
            for region, pts in BODY_REGIONS.items():
                cols = [speeds[i] for i in pts if i in speeds]
                if cols:
                    raw = pd.concat(cols, axis=1).mean(axis=1)
                    m[f"move_{region}"] = (raw.rolling(win, min_periods=1, center=True).median()
                                           .where(raw.notna()).round(4))
        m.to_csv(as_dir(out) / f"measures_{l}.csv", index=False)
        avail[l] = {c: round(float(m[c].mean()), 3) for c in ("smile", "mouth_open", "brow_raise", "hand_speed")
                    if c in m and m[c].notna().any()}
    return avail


def fmt_minutes(seconds):
    """'40 s', '12 min', '1 h 05 min' for progress messages."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    m = seconds // 60
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


# -------------------------------------------------------------- full pipeline
def modules(settings):
    """Which analyses are switched on (face, body, voice). Body tracking always runs: it keeps who is who."""
    m = {"face": True, "body": True, "voice": False}
    m.update(settings.extra.get("modules") or {})
    return m


def run_track(video, labels, out_dir, settings: Settings,
              progress: Callable[[float, str], None] = lambda f, m: None,
              should_stop: Callable[[], bool] = lambda: False, preview: Callable | None = None,
              reuse: bool = False):
    """Stage 1: who is who, body pose and each person's face crop track (crops_<person>.csv).
    New layout: the tracking goes into the shared tracking folder; reuse=True takes it from there instead
    of tracking again (an earlier run with the same tracking settings)."""
    from .crops import make_crops
    out_dir = as_dir(out_dir)
    new_layout = isinstance(out_dir, RunDir)
    mods = modules(settings)
    t_start = time.time()
    body = settings.extra.get("body_points", "mediapipe")
    if not mods["body"]:
        body = "mediapipe"                 # Body switched off: tracking only, no heavy body model
    heavy = body != "mediapipe"
    heavy_key = body
    track_share = 0.45 if heavy else 0.97   # the heavy body model gets most of the progress bar
    if reuse and new_layout:
        from .upgrade import fix_tracking
        fix_tracking(out_dir.tracking)               # tracking made before 24 Nov 2026: correct its head angles
        t_sum = json.loads((out_dir.tracking / "tracking_summary.json").read_text())
        summary = {k: v for k, v in t_sum.items() if k not in ("stage", "modules", "body_model", "au_method")}
        summary["tracking_reused"] = out_dir.tracking.name
        summary["reused_tracking_runtime_s"] = t_sum.get("tracking_runtime_s", t_sum.get("runtime_s"))
        summary["settings"] = asdict(settings)
        track_share = 0.02 if heavy else 0.5
        progress(track_share, f"Using the earlier tracking ({out_dir.tracking.name})")
        if mods["face"] and not (out_dir.tracking / f"crops_{labels[0]}.csv").exists():
            out_dir.mode = "track"
            summary["crops"] = make_crops(out_dir, labels, fps=summary.get("fps"))
            out_dir.mode = "run"
    else:
        if new_layout:
            out_dir.mode = "track"                   # who is who, faces, body points, crops: shared folder
        summary = analyse(video, labels, out_dir, settings, progress=lambda f, m: progress(track_share * f, m),
                          should_stop=should_stop, preview=preview)
        if mods["face"]:
            progress(track_share + 0.005, "Making each person's face crops…")
            summary["crops"] = make_crops(out_dir, labels, fps=summary.get("fps"))
        summary["head_angles"] = "xyz"              # see upgrade.py
        if new_layout:
            out_dir.mode = "run"
            (out_dir.tracking / "tracking_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    summary["modules"] = mods
    if heavy and not summary.get("stopped_early") and not should_stop():
        from .body_models import BODY_MODELS, run_openpose, run_vitpose
        fps, per_s = summary["fps"], summary.get("analysed_per_second") or settings.rate
        eff = fps / per_s if per_s else 1
        step = int(round(eff)) if abs(eff - round(eff)) < 1e-6 else 1
        t0 = time.time()

        def body_progress(f, m):
            el = time.time() - t0
            left = el / f * (1 - f) if 0.02 < f < 1 else None
            extra = f" · {fmt_minutes(el)} so far" + (f", about {fmt_minutes(left)} left" if left is not None else "")
            progress(track_share + 0.01 + (0.97 - track_share - 0.01) * f, m + extra)

        if body == "openpose":
            run_openpose(video, out_dir, labels, step, progress=body_progress, should_stop=should_stop)
        else:
            run_vitpose(video, out_dir, labels, progress=body_progress, should_stop=should_stop)
        if should_stop():
            # stopped during the heavy body model: tracking itself is complete, so keep MediaPipe's points
            # (never half a video of OpenPose/ViTPose) and let the user go on to the crop review
            body = "mediapipe"
            summary["body_model"] = "MediaPipe"
            summary["body_model_note"] = f"{BODY_MODELS[heavy_key]} was stopped by the user; MediaPipe body points kept."
        else:
            summary["body_model"] = BODY_MODELS[body]
    else:
        summary["body_model"] = "MediaPipe"
    if (mods["body"] and settings.extra.get("hands") and not summary.get("stopped_early")
            and not should_stop()):
        from .hands import available as hands_ok, run_hands
        ok, why = hands_ok(Path(settings.pose_model).parent)
        if ok:
            progress(0.97, "Hands: finding hand points…")
            found = run_hands(video, out_dir, labels, Path(settings.pose_model).parent,
                              progress=lambda f, m: progress(0.97 + 0.02 * f, m), should_stop=should_stop)
            if found is None:
                summary["hands_note"] = "Hand points were stopped by the user; none kept."
            else:
                summary["hands_found_pct"] = found
        else:
            summary["hands_note"] = why
    if not summary.get("stopped_early"):
        if mods["body"] or not new_layout:
            from .body_models import use_body_model
            use_body_model(out_dir, labels, body, summary["fps"], strict=False)   # raw points; cleaning in Preprocessing
            summary["strict_body_points"] = False
        else:                                        # Body off: the tracking points are only used inside
            compute_measures(out_dir, labels, summary["fps"])
    summary["stage"] = "tracked"
    summary["tracking_runtime_s"] = round(time.time() - t_start, 1)   # this run's tracking and body model
    summary["runtime_s"] = summary["tracking_runtime_s"]
    if new_layout and not reuse:
        t_sum_file = out_dir.tracking / "tracking_summary.json"
        try:
            ts = json.loads(t_sum_file.read_text())
            ts["tracking_runtime_s"] = summary["tracking_runtime_s"]
            t_sum_file.write_text(json.dumps(ts, indent=2, default=float))
        except (OSError, ValueError):
            pass
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    if new_layout:
        _index(out_dir, video)
    progress(1.0, "Tracking done")
    return summary


def _index(out_dir, video):
    try:
        write_index(out_dir.root.parent.parent, Path(video).name)
    except Exception:                                # the index must never stop an analysis
        import traceback
        traceback.print_exc()


def _publish(out_dir, labels, mods):
    """Result files for researchers made from the working files (new layout): head pose when Face is on,
    body movement when Body is on. Same frame and time_s columns as every other result file."""
    for l in labels:
        try:
            m = pd.read_csv(out_dir / f"measures_{l}.csv")
        except OSError:
            continue
        if mods.get("face", True):
            m[["frame", "time_s", "head_yaw", "head_pitch", "head_roll"]].to_csv(     # degrees
                out_dir / f"head_pose_{l}.csv", index=False)
        if mods.get("body", True):
            cols = [c for c in ("torso_speed", "hand_speed") if c in m] + [c for c in m if c.startswith("move_")]
            m[["frame", "time_s"] + cols].to_csv(out_dir / f"body_movement_{l}.csv", index=False)


def run_faces(video, labels, out_dir, settings: Settings,
              progress: Callable[[float, str], None] = lambda f, m: None,
              should_stop: Callable[[], bool] = lambda: False):
    """Stage 3: face analysis on the (reviewed) crops with the chosen AU method, then the summary and guide (raw results)."""
    from .au_methods import METHODS
    from .crops import mediapipe_on_crops
    out_dir = as_dir(out_dir)
    t_faces = time.time()
    summary = json.loads((out_dir / "summary.json").read_text())
    summary["_face_start"] = t_faces
    mods = summary.get("modules") or modules(settings)
    if not mods["face"]:
        return _finish(out_dir, labels, settings, summary, progress)
    method = METHODS[settings.au_method]
    ok, why = method.available(settings)
    if not ok:
        raise RuntimeError(f"{method.name} is not available: {why}")
    if method.key in ("mediapipe", "landmarks") and settings.extra.get("mediapipe_on_crops", True):
        mediapipe_on_crops(video, out_dir, labels, settings, progress=lambda f, m="": progress(0.5 * f, m),
                           should_stop=should_stop)
        summary["face_on_crops"] = True
        start = 0.5
    else:
        start = 0.0
    if should_stop():
        return summary
    method.run(video, out_dir, labels, settings,
               progress=lambda f, m="": progress(start + (0.98 - start) * f, m), should_stop=should_stop)
    if should_stop():
        summary["stopped_early"] = True
        summary.pop("_face_start", None)
        summary["note"] = "Stopped during the face analysis; face results are incomplete."
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        return summary
    info = json.loads((out_dir / "au_info.json").read_text())
    summary["au_method"] = {k: info[k] for k in ("method", "method_name", "scale")}
    review = out_dir / "crop_review.json"
    if review.exists():
        summary["crop_review"] = json.loads(review.read_text())
    return _finish(out_dir, labels, settings, summary, progress)


def _finish(out_dir, labels, settings, summary, progress):
    """Summary table and results guide (all stages and module choices). Results are raw: nothing is filtered
    here; frames and points are cleaned in the Preprocessing tab."""
    if not (summary.get("modules") or {}).get("face", True):
        summary["au_method"] = {"method": "none", "method_name": "Face analysis switched off", "scale": ""}
    summary["raw"] = True
    summary["stage"] = "done"
    from .upgrade import VERSION
    summary["results_version"], summary["head_angles"] = VERSION, "xyz"
    t_face = summary.pop("_face_start", None)
    if t_face is not None:                       # run time = this run's tracking (0 when reused) + faces
        summary["face_runtime_s"] = round(time.time() - t_face, 1)
        summary["runtime_s"] = round(float(summary.get("tracking_runtime_s") or 0) + summary["face_runtime_s"], 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    progress(0.995, "Writing summary and results guide…")
    from .report import write_reports
    write_reports(out_dir, labels)
    mods = summary.get("modules") or {}
    if isinstance(out_dir, RunDir):
        _publish(out_dir, labels, mods)
    if isinstance(out_dir, RunDir):
        _index(out_dir, summary.get("video") or "")
    progress(1.0, "Done")
    return summary


def run_all(video, labels, out_dir, settings: Settings,
            progress: Callable[[float, str], None] = lambda f, m: None,
            should_stop: Callable[[], bool] = lambda: False, preview: Callable | None = None,
            reuse: bool = False):
    """All three stages without stopping for review: track, make crops, analyse faces."""
    # share of the progress bar for tracking, by how long the face method usually takes after it
    share = {"openface": 0.5, "pyfeat": 0.3}.get(settings.au_method, 0.7)
    if not modules(settings)["face"]:
        share = 0.97
    if reuse:
        share = 0.1 if settings.extra.get("body_points", "mediapipe") == "mediapipe" else 0.6
    s1 = run_track(video, labels, out_dir, settings, progress=lambda f, m: progress(share * f, m),
                   should_stop=should_stop, preview=preview, reuse=reuse)
    if should_stop():
        return s1
    return run_faces(video, labels, out_dir, settings, progress=lambda f, m: progress(share + (1 - share) * f, m),
                     should_stop=should_stop)
