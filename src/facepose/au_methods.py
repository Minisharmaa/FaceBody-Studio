"""
au_methods.py — interchangeable methods for facial action units (AUs).

Every method works on the faces that the identity step (method G) already assigned
to each person, and writes the same files:

    au_<person>.csv   frame, time_s, face_found, AU01, AU02, ... (+ method extras)
    au_info.json      which method, its version, the scale of the AU values, notes

The AU values keep each method's own scale (see SCALE below); au_info.json records
it so results from different methods are never mixed up silently.
"""
from __future__ import annotations

import json
import re
import warnings
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .layout import as_dir, wpath

import cv2
import numpy as np
import pandas as pd

# MediaPipe blendshape(s) that describe the same movement as each AU (left/right averaged)
BLEND_FOR_AU = {
    "AU01": ["browInnerUp"], "AU02": ["browOuterUpLeft", "browOuterUpRight"],
    "AU04": ["browDownLeft", "browDownRight"], "AU05": ["eyeWideLeft", "eyeWideRight"],
    "AU06": ["cheekSquintLeft", "cheekSquintRight"], "AU07": ["eyeSquintLeft", "eyeSquintRight"],
    "AU09": ["noseSneerLeft", "noseSneerRight"], "AU10": ["mouthUpperUpLeft", "mouthUpperUpRight"],
    "AU12": ["mouthSmileLeft", "mouthSmileRight"], "AU14": ["mouthDimpleLeft", "mouthDimpleRight"],
    "AU15": ["mouthFrownLeft", "mouthFrownRight"], "AU17": ["mouthShrugLower"],
    "AU20": ["mouthStretchLeft", "mouthStretchRight"], "AU24": ["mouthPressLeft", "mouthPressRight"],
    "AU26": ["jawOpen"], "AU28": ["mouthRollLower", "mouthRollUpper"], "AU45": ["eyeBlinkLeft", "eyeBlinkRight"],
}

AU_NAMES = {
    "AU01": "inner brow raiser", "AU02": "outer brow raiser", "AU04": "brow lowerer", "AU05": "upper lid raiser",
    "AU06": "cheek raiser", "AU07": "lid tightener", "AU09": "nose wrinkler", "AU10": "upper lip raiser",
    "AU11": "nasolabial deepener", "AU12": "lip corner puller (smile)", "AU14": "dimpler",
    "AU15": "lip corner depressor", "AU17": "chin raiser", "AU20": "lip stretcher", "AU23": "lip tightener",
    "AU24": "lip pressor", "AU25": "lips part", "AU26": "jaw drop", "AU28": "lip suck", "AU43": "eyes closed",
    "AU45": "blink",
}
for _k, _v in {"AU13": "sharp lip puller", "AU16": "lower lip depressor", "AU18": "lip pucker",
               "AU22": "lip funneler", "AU27": "mouth stretch", "AU38": "nostril dilator",
               "AU51": "head turn left", "AU52": "head turn right", "AU53": "head up", "AU54": "head down",
               "AU55": "head tilt left", "AU56": "head tilt right", "AU57": "head forward", "AU58": "head back",
               "AU61": "eyes turn left", "AU62": "eyes turn right", "AU63": "eyes up", "AU64": "eyes down"}.items():
    AU_NAMES.setdefault(_k, _v)


class AUMethod:
    key = ""
    name = ""
    scale = ""
    description = ""

    def available(self, settings) -> tuple[bool, str]:
        return True, ""

    def run(self, video, out_dir, labels, settings, progress=lambda f, m="": None, should_stop=lambda: False):
        raise NotImplementedError

    def _write_info(self, out_dir, aus, notes, extra=None):
        info = dict(method=self.key, method_name=self.name, scale=self.scale, aus=aus,
                    au_names={a: AU_NAMES.get(a, "") for a in aus}, notes=notes)
        info.update(extra or {})
        (as_dir(out_dir) / "au_info.json").write_text(json.dumps(info, indent=2))


# --------------------------------------------------------------------- MediaPipe
class MediaPipeAU(AUMethod):
    key = "mediapipe"
    name = "MediaPipe (built-in)"
    scale = "0-1 blendshape coefficient (approximate AU; not FACS intensity)"
    description = ("Uses MediaPipe's face model, already run during analysis. AU values are mapped from "
                   "MediaPipe blendshapes and are approximate. AU06 and AU09 never activated in our tests, and AU10 "
                   "reacts to an open mouth rather than a raised upper lip.")

    def run(self, video, out_dir, labels, settings, progress=lambda f, m="": None, should_stop=lambda: False):
        out_dir = as_dir(out_dir)
        for li, lab in enumerate(labels):
            f = pd.read_csv(out_dir / f"face_{lab}.csv")
            au = pd.DataFrame({"frame": f.frame, "time_s": f.time_s, "face_found": f.detected})
            for a, blends in BLEND_FOR_AU.items():
                cols = [f"bs_{b}" for b in blends if f"bs_{b}" in f]
                au[a] = f[cols].mean(axis=1).round(4) if cols else np.nan
            au.to_csv(out_dir / f"au_{lab}.csv", index=False)
            progress((li + 1) / len(labels), "Writing AU table…")
        self._write_info(out_dir, list(BLEND_FOR_AU), [
            "Approximate AUs from MediaPipe blendshapes (expert mapping, Turrisi et al. 2026); not validated "
            "against FACS-coded frames.",
            "AU06 (cheek raiser) and AU09 (nose wrinkler) hardly move with this method, so they "
            "cannot be used for expressions such as happiness (AU6 + AU12).",
            "In a posed test, AU10 (upper lip raiser) was strong in no disgust frame but in most surprise frames: "
            "it follows an open mouth, not a raised upper lip. It is left out of expression patterns.",
            "Agreement with Py-Feat was good for AU12 (smile) and moderate for AU45/AU43 (eyes closing).",
        ], dict(reliability={"AU12": "good on clear smiles", "AU06": "does not activate",
                             "AU09": "does not activate",
                             "AU10": "follows mouth opening, not upper lip raising"}))


# ---------------------------------------------------------- face crops (shared)
def pose_head(p, n=None):
    """Centre of a person's pose head points (nose, eyes, ears) per row; NaN when not visible."""
    if "k0_x" not in p:
        nan = np.full(len(p) if n is None else n, np.nan)
        return nan, nan.copy()
    hx = np.stack([p[f"k{i}_x"] for i in range(11)], 1)
    hy = np.stack([p[f"k{i}_y"] for i in range(11)], 1)
    hv = np.stack([p[f"k{i}_vis"] for i in range(11)], 1) > 0.3
    m = hv.sum(1)
    with np.errstate(all="ignore"):
        x = np.where(m >= 2, np.nansum(np.where(hv, hx, 0), 1) / np.maximum(m, 1), np.nan)
        y = np.where(m >= 2, np.nansum(np.where(hv, hy, 0), 1) / np.maximum(m, 1), np.nan)
    return x, y


class OtherPersonMask:
    """Greys out the other person, using MediaPipe's body outline (segmentation mask), so a face
    model looking at one person's crop cannot pick up the other person's face."""

    def __init__(self, pose_model):
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.mp = __import__("mediapipe")
        self.det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(pose_model)),
            running_mode=vision.RunningMode.IMAGE, num_poses=2, output_segmentation_masks=True,
            min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4))
        self.used = 0

    def grey_out_other(self, img, own_head, other_head):
        H, W = img.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        res = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not res.pose_landmarks or not res.segmentation_masks:
            return img
        heads = []
        for lm in res.pose_landmarks:
            pts = [(p.x * W, p.y * H) for p in lm[:11] if (p.visibility or 0) > 0.3]
            heads.append(np.mean(pts, 0) if len(pts) >= 2 else np.array([np.nan, np.nan]))
        d_own = [np.hypot(*(h - own_head)) for h in heads]
        d_oth = [np.hypot(*(h - other_head)) for h in heads]
        j = int(np.nanargmin(d_oth)) if not all(np.isnan(d_oth)) else None
        if j is None or (len(heads) > 1 and d_own[j] < d_oth[j]):
            return img                                  # cannot tell the other person apart: leave as is
        other = res.segmentation_masks[j].numpy_view()
        other = other.reshape(H, W) if other.size == H * W else cv2.resize(other.squeeze(), (W, H))
        keep = np.zeros((H, W), bool)
        for i, m in enumerate(res.segmentation_masks):
            if i != j:
                mm = m.numpy_view()
                mm = mm.reshape(H, W) if mm.size == H * W else cv2.resize(mm.squeeze(), (W, H))
                keep |= mm > 0.5                         # never grey out this person's own body
        grey = cv2.dilate((other > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~keep
        out = img.copy()
        out[grey] = 128
        self.used += 1
        return out

    def close(self):
        self.det.close()


def face_crops(video, face_csv, every_n_rows=1, size=256, scale=2.0, smooth=5, pose_csv=None,
               other_pose_csv=None, masker=None, with_geometry=False, root=None, label=None, other_label=None):
    """Yield (row, crop) for each analysed frame of one person: a square crop around their
    face (smoothed centre), or None when no face was found. With pose_csv, frames without a
    face are cropped around the person's head from their body pose instead, so a face model
    that does its own detection (OpenFace) can still look for the face there."""
    face_csv = Path(face_csv)
    label = label or face_csv.stem[len("face_"):]
    root = root if root is not None else face_csv.parent
    from .crops import crop_frames, crops_path
    if crops_path(root, label).exists():                    # reviewed crop track from stage 1/2
        other = other_label or (Path(other_pose_csv).stem[len("pose_"):] if other_pose_csv is not None else None)
        yield from crop_frames(video, root, label, size=size, every_n_rows=every_n_rows,
                               masker=masker, other_label=other, with_geometry=with_geometry)
        return
    f = pd.read_csv(face_csv)
    ok = f.detected == 1
    cx, cy = f.cx.where(ok), f.cy.where(ok)
    side = (np.maximum(f.w, f.h) * scale).where(ok)
    if pose_csv is not None and Path(pose_csv).exists():
        p = pd.read_csv(pose_csv)
        if len(p) == len(f) and "k0_x" in p:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hx = np.stack([p[f"k{i}_x"] for i in range(11)], 1)
                hy = np.stack([p[f"k{i}_y"] for i in range(11)], 1)
                hv = np.stack([p[f"k{i}_vis"] for i in range(11)], 1) > 0.3
                n = hv.sum(1)
                mx = np.where(n >= 2, np.nansum(np.where(hv, hx, 0), 1) / np.maximum(n, 1), np.nan)
                my = np.where(n >= 2, np.nansum(np.where(hv, hy, 0), 1) / np.maximum(n, 1), np.nan)
                spread = np.where(n >= 2, np.nanmax(np.where(hv, hx, np.nan), 1) - np.nanmin(np.where(hv, hx, np.nan), 1), np.nan)
                arm = np.nanmean(np.stack([np.hypot(p[f"k{a}_x"] - p[f"k{b}_x"], p[f"k{a}_y"] - p[f"k{b}_y"])
                                           .where((p[f"k{a}_vis"] > 0.5) & (p[f"k{b}_vis"] > 0.5))
                                           for a, b in ((11, 13), (12, 14))], 1), 1)
                est = np.fmax(2.4 * spread, 1.2 * arm)
                use = ~ok & (p.detected == 1) & ~np.isnan(mx)
                cx, cy = cx.where(~use, mx), cy.where(~use, my)
                side = side.where(~use, pd.Series(est, index=f.index))
                ok = ok | use
    cx = cx.interpolate(limit=15).rolling(smooth, min_periods=1, center=True).mean()
    cy = cy.interpolate(limit=15).rolling(smooth, min_periods=1, center=True).mean()
    side = side.interpolate(limit=15).rolling(15, min_periods=1, center=True).median()
    detected = ok
    ohx = ohy = None
    if other_pose_csv is not None and Path(other_pose_csv).exists():
        ohx, ohy = pose_head(pd.read_csv(other_pose_csv), len(f))
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    next_pos = None
    for i, r in f.iloc[::every_n_rows].iterrows():
        fr = int(r.frame)
        if next_pos is not None and 0 <= fr - next_pos <= 8:
            for _ in range(fr - next_pos):
                cap.grab()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        good, img = cap.read()
        next_pos = fr + 1 if good else None
        if not good or not detected[i] or np.isnan(cx[i]) or np.isnan(side[i]):
            yield (r, None, None) if with_geometry else (r, None)
            continue
        s = max(48, side[i])
        ox = oy = np.nan
        if ohx is not None and i < len(ohx):
            ox, oy = ohx[i], ohy[i]
        if masker is not None and ox == ox and abs(ox - cx[i]) < 0.75 * s and abs(oy - cy[i]) < 0.75 * s:
            img = masker.grey_out_other(img, (cx[i], cy[i]), (ox, oy))
        x0, y0 = int(max(0, cx[i] - s / 2)), int(max(0, cy[i] - s / 2))
        x1, y1 = int(min(W, cx[i] + s / 2)), int(min(H, cy[i] + s / 2))
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            yield (r, None, None) if with_geometry else (r, None)
            continue
        k = size / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        ph, pw = size - crop.shape[0], size - crop.shape[1]
        crop = cv2.copyMakeBorder(crop, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_CONSTANT)
        if with_geometry:
            yield r, crop, (x0, y0, k, pw // 2, ph // 2, cx[i], cy[i], s, ox, oy)
        else:
            yield r, crop
    cap.release()


# ------------------------------------------------------------------------ Py-Feat
class PyFeatAU(AUMethod):
    key = "pyfeat"
    name = "Py-Feat"
    scale = "0-1 probability that the AU is present (Py-Feat XGBoost classifier)"
    description = ("Trained AU classifier (Cheong et al., Py-Feat). Slower; runs on each person's face crops "
                   "at the chosen rate, in its own Python environment (pyfeat_env) so its libraries do not "
                   "clash with the app's.")

    @staticmethod
    def env_python(settings=None):
        """Python of Py-Feat's own environment: settings 'pyfeat_python', else <project>/pyfeat_env."""
        own = (settings.extra.get("pyfeat_python") if settings is not None else None)
        if own and Path(own).exists():
            return Path(own)
        root = Path(__file__).resolve().parents[2]
        for p in (root / "pyfeat_env" / "Scripts" / "python.exe", root / "pyfeat_env" / "bin" / "python"):
            if p.exists():
                return p
        return None

    def available(self, settings):
        if self.env_python(settings) is not None:
            return True, ""
        try:
            import feat  # noqa: F401
            return True, ""
        except Exception:
            return False, ("Py-Feat is not installed yet. To add it, open the add-ons folder inside the FaceBody "
                           "Studio folder and double-click 'Add Py-Feat' (needs internet, about 3 GB).")

    def run(self, video, out_dir, labels, settings, progress=lambda f, m="": None, should_stop=lambda: False):
        out_dir = as_dir(out_dir)
        rate = float(settings.extra.get("pyfeat_fps", 5.0))       # 0 = every analysed frame
        tmp = Path(tempfile.mkdtemp(prefix="facepose_feat_"))
        per = {}
        # 1. face crops for every person (one image per sampled frame)
        progress(0.0, "Py-Feat: preparing face crops…")
        for li, lab in enumerate(labels):
            f = pd.read_csv(out_dir / f"face_{lab}.csv")
            analysed_fps = 1.0 / float(np.median(np.diff(f.time_s))) if len(f) > 1 else (rate or 10.0)
            every = 1 if rate <= 0 else max(1, int(round(analysed_fps / rate)))
            rows, paths = [], []
            for r, crop in face_crops(video, out_dir / f"face_{lab}.csv", every_n_rows=every, root=out_dir, label=lab):
                rows.append(r)
                if crop is None:
                    paths.append(None)
                    continue
                p = tmp / f"{li}_{int(r.frame):07d}.jpg"
                cv2.imwrite(str(p), crop)
                paths.append(str(p))
            per[lab] = (rows, paths)
            if should_stop():
                break
        todo = [p for _, paths in per.values() for p in paths if p]
        # 2. Py-Feat on all crops at once (the models load once)
        res, device = self._detect(todo, settings, progress, should_stop)
        # 3. results per person
        aus_all = [c for c in res.columns if re.fullmatch(r"AU\d+", c)] if len(res) else None
        emo_cols = [f"emotion_{e}" for e in ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")
                    if len(res) and e in res]
        for lab, (rows, paths) in per.items():
            base = pd.DataFrame(rows)[["frame", "time_s"]].reset_index(drop=True)
            base["input"] = paths
            r = res[res["input"].isin([p for p in paths if p])] if len(res) and "input" in res else pd.DataFrame()
            if len(r):
                r = r.copy()
                r["dist"] = np.hypot(r.FaceRectX + r.FaceRectWidth / 2 - 128, r.FaceRectY + r.FaceRectHeight / 2 - 128)
                r = r.dropna(subset=["FaceRectX"]).sort_values("dist").groupby("input").head(1)
                aus_all = [c for c in r.columns if re.fullmatch(r"AU\d+", c)]
                emos = [c for c in ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral") if c in r]
                pose = [c for c in ("Pitch", "Roll", "Yaw") if c in r]
                for c in pose:                           # Py-Feat's own head pose, radians -> degrees
                    r[f"pyfeat_pose_{c.lower()}"] = np.degrees(r[c].astype(float))
                r = r[["input"] + aus_all + emos + [f"pyfeat_pose_{c.lower()}" for c in pose]].rename(
                    columns={e: f"emotion_{e}" for e in emos})
                base = base.merge(r, on="input", how="left")
            for c in (aus_all or []) + emo_cols:             # same columns for everyone (e.g. stopped early)
                if c not in base:
                    base[c] = np.nan
            base["face_found"] = base[aus_all[0]].notna().astype(int) if aus_all and aus_all[0] in base else 0
            base.drop(columns=["input"]).to_csv(out_dir / f"au_{lab}.csv", index=False)
        shutil.rmtree(tmp, ignore_errors=True)
        self._write_info(out_dir, aus_all or [], [
            ("Every analysed frame scored" if rate <= 0 else f"Sampled at about {rate:g} frames per second")
            + f" on each person's face crop; run on the {device}.",
            "Py-Feat can report 'eyes closed' (AU43) when eyes are open and looking down; "
            "check AU43 before use.",
            "Not validated on infants.",
            "pyfeat_pose_pitch/roll/yaw = Py-Feat's own head pose in degrees (its yaw sign is the mirror of "
            "MediaPipe's); the quality filter uses its yaw for the head-turn limit.",
        ], dict(sample_fps=rate, device=device))

    def _detect(self, paths, settings, progress, should_stop):
        """Py-Feat on a list of image files: in its own environment when there is one, else in this Python.
        Returns (results table with an 'input' column, device used)."""
        if not paths:
            return pd.DataFrame(), "processor"
        exe = self.env_python(settings)
        if exe is None:                              # Py-Feat installed in the app's own Python
            from feat import Detectorv1
            progress(0.0, "Loading Py-Feat models…")
            det = Detectorv1(au_model="xgb", emotion_model="resmasknet", identity_model=None, gaze_model=None)
            parts = []
            for b in range(0, len(paths), 16):
                if should_stop():
                    break
                parts.append(det.detect(paths[b:b + 16], data_type="image", batch_size=8, progress_bar=False))
                progress(min(b + 16, len(paths)) / len(paths), f"Py-Feat: face {min(b + 16, len(paths)):,} of {len(paths):,}")
            return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()), "processor"
        work = Path(tempfile.mkdtemp(prefix="facepose_feat_run_"))
        lst, out, log = work / "images.txt", work / "results.csv", work / "worker_log.txt"
        lst.write_text("\n".join(paths), encoding="utf-8")
        cmd = [str(exe), str(Path(__file__).with_name("pyfeat_worker.py")), "--list", str(lst), "--out", str(out),
               "--device", str(settings.extra.get("pyfeat_device", "auto"))]
        progress(0.0, "Py-Feat: loading its models (about a minute)…")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        device = "processor"
        with open(log, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=lf, text=True, bufsize=1, creationflags=flags)
            t0 = time.time()
            for line in proc.stdout:
                if should_stop():
                    proc.kill()
                    break
                parts = line.split()
                if parts[:1] == ["DEVICE"]:
                    device = "graphics card (" + " ".join(parts[2:]) + ")" if parts[1] == "cuda" else "processor"
                elif parts[:1] == ["PROGRESS"] and len(parts) == 3:
                    done, total = int(parts[1]), max(1, int(parts[2]))
                    if done == 0:
                        t0 = time.time()                 # models loaded: time faces from here
                    el = time.time() - t0
                    extra = f" · {el / max(done, 1):.2f} s per face" if done else ""
                    progress(done / total, f"Py-Feat on the {device.split(' (')[0]}: face {done:,} of {total:,}{extra}")
            proc.wait()
        if should_stop():                            # keep the faces scored before Stop
            try:
                return pd.read_csv(out), device
            except Exception:
                return pd.DataFrame(), device
        if proc.returncode != 0 or not out.exists():
            tail = log.read_text(encoding="utf-8", errors="replace")[-1500:] if log.exists() else ""
            raise RuntimeError(f"Py-Feat stopped with an error (code {proc.returncode}). Last lines:\n{tail}")
        res = pd.read_csv(out)
        shutil.rmtree(work, ignore_errors=True)
        return res, device


# ----------------------------------------------------------------------- OpenFace
def check_face_position(of, geoms, centre_tol=0.3):
    """Map OpenFace's 2D landmarks back to the video frame and keep a face only if it sits at the
    centre of the crop (where this person's face was expected) and nearer to this person than to
    the other person's head. Returns face x, face y (frame pixels) and a keep flag per row."""
    n = len(of)
    fx, fy, keep = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    xs = [c for c in of.columns if re.fullmatch(r"x_\d+", c)]
    ys = [c for c in of.columns if re.fullmatch(r"y_\d+", c)]
    if not xs:
        return fx, fy, np.ones(n, bool)                  # no landmarks written: cannot check
    lx, ly = of[xs].to_numpy(float).mean(1), of[ys].to_numpy(float).mean(1)
    for i in range(min(n, len(geoms))):
        g = geoms[i]
        if g is None or not np.isfinite(lx[i]):
            continue
        x0, y0, k, pl, pt, cx, cy, side, ox, oy = g
        fx[i], fy[i] = (lx[i] - pl) / k + x0, (ly[i] - pt) / k + y0
        d_own = np.hypot(fx[i] - cx, fy[i] - cy)
        ok = d_own < centre_tol * side
        if ok and ox == ox:
            ok = d_own < np.hypot(fx[i] - ox, fy[i] - oy)
        keep[i] = ok
    return fx, fy, keep


OPENFACE_EXE = ("FeatureExtraction.exe", "FeatureExtraction")


def find_openface(roots=None, max_depth=4):
    """Look for OpenFace's FeatureExtraction program in the face_pose folder (and the folder above
    it), so users only have to download OpenFace and put it there. Returns the path or ""."""
    if roots is None:
        app = Path(__file__).resolve().parents[2]
        roots = [app, app.parent]
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for depth in range(max_depth + 1):
            for name in OPENFACE_EXE:
                hits = sorted(root.glob("/".join(["*"] * depth + [name])))
                hits = [h for h in hits if h.is_file()]
                if hits:
                    return str(hits[0])
    return ""


def openface_models_missing(exe):
    """OpenFace needs its landmark model files (downloaded separately by download_models.ps1)."""
    model = Path(exe).parent / "model" / "patch_experts"
    if not model.is_dir():
        return f"OpenFace's model folder is missing next to {Path(exe).name}."
    if not list(model.glob("cen_patches_*.dat")):
        return ("OpenFace is installed but its models are not downloaded yet. In the OpenFace folder, "
                "right-click download_models.ps1 and choose 'Run with PowerShell', then try again.")
    return ""


def _drop_crop_videos(work, settings):
    """The face-crop videos made for OpenFace, and OpenFace's own landmark videos, show participants' faces:
    deleted unless the user keeps them. Returns True when they are kept."""
    keep = bool(settings.extra.get("keep_openface_crops", False))
    if not keep:
        for v in list(Path(work).glob("*_faces.avi")) + list(Path(work).glob("*_openface_landmarks.*")):
            try:
                v.unlink()
            except OSError:
                pass
    return keep


def _save_landmark_video(tracked, dest):
    """OpenFace's own video (-tracked: face crop with its 68 points, head box and gaze) re-saved as an MP4
    that standard players open. Returns the path written, or None."""
    from .overlay import check_video_file, video_writer
    cap = cv2.VideoCapture(str(tracked))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer, _ = video_writer(dest, fps, size)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        writer.write(img)
    writer.release()
    cap.release()
    if not check_video_file(dest):
        return None
    try:
        Path(tracked).unlink()
    except OSError:
        pass
    return dest


class OpenFaceAU(AUMethod):
    key = "openface"
    name = "OpenFace 2.0"
    scale = "AUxx: intensity 0-5 (OpenFace AU_r); AUxx_present: 0/1 (OpenFace AU_c)"
    description = ("Runs your OpenFace 2.0 FeatureExtraction program on a face-crop video of each person, "
                   "made from the identity step. OpenFace is not bundled (academic licence); "
                   "set the path to FeatureExtraction(.exe) once.")

    def available(self, settings):
        exe = settings.extra.get("openface_exe", "") or find_openface()
        if not exe:
            return False, ("OpenFace was not found. Download OpenFace 2.2 for Windows and put its folder "
                           "inside the FaceBody Studio folder, or use 'Locate OpenFace…'.")
        if not Path(exe).exists():
            return False, f"FeatureExtraction not found at {exe}"
        missing = openface_models_missing(exe)
        if missing:
            return False, missing
        settings.extra["openface_exe"] = str(exe)
        return True, ""

    def run(self, video, out_dir, labels, settings, progress=lambda f, m="": None, should_stop=lambda: False):
        out_dir = as_dir(out_dir)
        exe = settings.extra["openface_exe"]
        work = out_dir / "openface_work"
        work.mkdir(exist_ok=True)
        aus, checks = [], {}
        for li, lab in enumerate(labels):
            f = pd.read_csv(out_dir / f"face_{lab}.csv")
            analysed_fps = 1.0 / float(np.median(np.diff(f.time_s))) if len(f) > 1 else 15.0
            crop_video = work / f"{lab}_faces.avi"
            writer = cv2.VideoWriter(str(crop_video), cv2.VideoWriter_fourcc(*"MJPG"), analysed_fps, (320, 320))
            grey = np.full((320, 320, 3), 128, np.uint8)
            other_lab = [o for o in labels if o != lab][0] if len(labels) > 1 else None
            masker = OtherPersonMask(settings.pose_model) if settings.extra.get("mask_other", True) and other_lab else None
            geoms, n = [], 0
            for r, crop, g in face_crops(video, out_dir / f"face_{lab}.csv", size=320,
                                         pose_csv=out_dir / f"pose_{lab}.csv",
                                         other_pose_csv=out_dir / f"pose_{other_lab}.csv" if other_lab else None,
                                         masker=masker, with_geometry=True, root=out_dir, label=lab,
                                         other_label=other_lab):
                writer.write(grey if crop is None else crop)
                geoms.append(g)
                n += 1
                if n % 50 == 0:
                    progress((li + 0.5 * n / len(f)) / len(labels), f"OpenFace: preparing {lab}'s face video…")
            writer.release()
            masked = masker.used if masker else 0
            if masker:
                masker.close()
            if should_stop():
                _drop_crop_videos(work, settings)
                return
            progress((li + 0.5) / len(labels), f"OpenFace: {lab} · starting")
            # OpenFace writes every output under the input's name; its own landmark video (-tracked, only when
            # the user keeps OpenFace videos) would overwrite the input, so its outputs go to a subfolder
            keep_videos = bool(settings.extra.get("keep_openface_crops", False))
            of_out = work / "openface_output"
            of_out.mkdir(exist_ok=True)
            cmd = [exe, "-f", str(crop_video), "-out_dir", str(of_out), "-aus", "-pose", "-gaze", "-2Dfp"]
            if keep_videos:
                cmd.append("-tracked")
            kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}     # no console window
            csv = of_out / f"{crop_video.stem}.csv"
            if csv.exists():
                csv.unlink()
            log_path = work / f"{crop_video.stem}_openface_log.txt"
            with open(log_path, "w", encoding="utf-8", errors="replace") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, **kw)
                # OpenFace writes its CSV row by row: count the rows to show real progress
                rows, pos, stopped = 0, 0, False
                while proc.poll() is None:
                    if should_stop():
                        proc.kill()
                        stopped = True
                        break
                    time.sleep(1.0)
                    if csv.exists():
                        with open(csv, "rb") as fh:
                            fh.seek(pos)
                            chunk = fh.read()
                            pos += len(chunk)
                            rows += chunk.count(b"\n")
                        done_n = max(0, rows - 1)
                        progress((li + 0.5 + 0.5 * min(1.0, done_n / max(1, n))) / len(labels),
                                 f"OpenFace: {lab} · {done_n:,} of {n:,} frames")
                proc.wait()
            if stopped:
                _drop_crop_videos(work, settings)
                return
            if proc.returncode != 0 or not csv.exists():
                _drop_crop_videos(work, settings)
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-500:] if log_path.exists() else ""
                raise RuntimeError(f"OpenFace failed for {lab}: {tail}")
            if keep_videos:
                tracked = of_out / f"{crop_video.stem}.avi"
                if tracked.exists():
                    _save_landmark_video(tracked, work / f"{lab}_openface_landmarks.mp4")
            of = pd.read_csv(csv)
            of.columns = [c.strip() for c in of.columns]
            of = of.sort_values("frame").reset_index(drop=True)
            k = min(len(of), len(f))
            out = pd.DataFrame({"frame": f.frame[:k].values, "time_s": f.time_s[:k].values})
            ok_of = (of.success[:k] == 1).values         # raw: every frame OpenFace tracked (cleaning in Preprocessing)
            fx, fy, fok = check_face_position(of.iloc[:k], geoms[:k])
            out["openface_face_x"], out["openface_face_y"] = fx, fy
            out["face_found_unchecked"] = ok_of.astype(int)
            out["face_found"] = (ok_of & fok).astype(int)
            out["mediapipe_face"] = f.detected[:k].values
            out["openface_confidence"] = of.confidence[:k].values
            r_cols = sorted(c for c in of.columns if c.startswith("AU") and c.endswith("_r"))
            c_cols = sorted(c for c in of.columns if c.startswith("AU") and c.endswith("_c"))
            for c in r_cols:
                out[c[:-2]] = of[c][:k].where(out.face_found == 1).values
            for c in c_cols:
                out[c[:-2] + "_present"] = of[c][:k].where(out.face_found == 1).values
            for c in ("pose_Rx", "pose_Ry", "pose_Rz", "gaze_angle_x", "gaze_angle_y"):
                if c in of:
                    out[f"openface_{c}"] = of[c][:k].values
            out.to_csv(out_dir / f"au_{lab}.csv", index=False)
            checks[lab] = dict(frames_greyed_other_person=int(masked),
                               openface_faces=int(ok_of.sum()), rejected_wrong_place=int((ok_of & ~fok).sum()))
            aus = [c[:-2] for c in r_cols]
            progress((li + 1) / len(labels), f"OpenFace: {lab} done")
        keep_videos = _drop_crop_videos(work, settings)
        self._write_info(out_dir, aus, [
            "OpenFace 2.0 run on a face-crop video of each person. Crops follow the face MediaPipe found for that "
            "person, or the person's head from the body pose when MediaPipe found no face; frames with neither "
            "are grey. face_found = OpenFace tracked this person's face (success = 1).",
            "AUxx = intensity 0-5 (AU_r); AUxx_present = presence 0/1 (AU_c). Raw values: every frame OpenFace "
            "tracked is kept, whatever its confidence (openface_confidence). Unsure frames are removed in the "
            "Preprocessing tab, where the cut-off is chosen.",
            "Same OpenFace models as in earlier OpenFace-based papers, but the input is our crop, not the "
            "original video, so values may differ slightly from running OpenFace on the full frame.",
            "When the other person's head comes near the crop, they are greyed out using MediaPipe's body outline. "
            "A face OpenFace finds is kept only if it sits at the centre of this person's crop and is nearer to "
            "this person's head than to the other person's (face_found_unchecked counts all OpenFace faces).",
            "The face-crop videos given to OpenFace, and OpenFace's own landmark videos, show the participants' faces; "
            + ("they were kept in work\\openface_work at the user's request (<person>_faces.avi = what OpenFace saw; "
               "<person>_openface_landmarks.mp4 = OpenFace's own video with its 68 points, head box and gaze)."
               if keep_videos else
               "they were deleted after the run ('? > Keep OpenFace videos' keeps them)."),
        ], dict(openface_exe=str(exe), checks=checks, crop_videos_kept=keep_videos))


class LandmarkAU(AUMethod):
    key = "landmarks"
    name = "MediaPipe landmarks (experimental)"
    scale = ("AUxx: 0-1 relative to the person's own range in this video; AUxx_present: 0/1; AUxx_level: FACS-style "
             "A-E for AUs calibrated against OpenFace (landmark geometry, not certified FACS coding)")
    description = ("EXPERIMENTAL: FaceBody Studio's own measure, not a published tool and not validated against FACS "
                   "coding; use it to explore, and report results from OpenFace or Py-Feat. "
                   "Measures 38 AUs (face, head and eye movements) from distances between MediaPipe's 478 face "
                   "points after removing head movement, compared with each person's neutral face (idea "
                   "from CToraq's 2024 Stackademic post; extended here). Gives a 0-1 strength "
                   "and presence. No A-E levels: a calibration against OpenFace did not "
                   "agree well enough. Experimental; best for blinks and mouth movements.")

    def run(self, video, out_dir, labels, settings, progress=lambda f, m="": None, should_stop=lambda: False):
        from .landmark_au import AUS, NAMES, load_calibration, landmark_aus
        out_dir = as_dir(out_dir)
        calib = load_calibration()
        for li, lab in enumerate(labels):
            f = pd.read_csv(out_dir / f"face_{lab}.csv")
            mesh = np.load(out_dir / f"facemesh_{lab}.npz")
            pts = mesh["points"].astype(float)
            frames = pd.Series(mesh["frames"])
            fi = f.drop_duplicates("frame").set_index("frame")
            head = pd.DataFrame({c: frames.map(fi[c]).values for c in ("yaw", "pitch") if c in fi})
            times = frames.map(fi.time_s).values if "time_s" in fi else None
            aus, feats = landmark_aus(pts, head=head if len(head.columns) else None, times=times, calib=calib)
            aus.insert(0, "frame", frames.values)
            aus.insert(1, "time_s", times)
            aus.insert(2, "face_found", np.isfinite(pts[:, :478, :]).all(axis=(1, 2)).astype(int))
            aus.to_csv(out_dir / f"au_{lab}.csv", index=False)
            feats.insert(0, "frame", frames.values)
            feats.round(5).to_csv(out_dir / f"landmark_features_{lab}.csv", index=False)
            progress((li + 1) / len(labels), "Landmark AUs…")
        cal = calib.get("aus", {})
        calibrated = sorted(a for a, c in cal.items() if c.get("cuts"))
        groups = {g: [a for a, v in AUS.items() if v[2] == g] for g in ("face", "experimental", "head", "gaze")}
        self._write_info(out_dir, list(NAMES), [
            "EXPERIMENTAL: FaceBody Studio's own landmark measure, not a published AU tool and not validated against "
            "FACS-coded frames. Use for exploration; report AUs from OpenFace or Py-Feat.",
            "AUs measured from MediaPipe face-point geometry after removing head movement (rotation, scale and "
            "position) by aligning each frame to the person's average face.",
            "AUxx = 0-1: 0 = the person's usual (median) value in this video, 1 = their strongest change (97th "
            "percentile). Relative to each person and video.",
            "AUxx_present = 0/1. AUxx_level = FACS-style intensity A (trace), B (slight), C (marked), D (severe), "
            "E (maximum), given only for AUs calibrated against OpenFace 2.2: " + (", ".join(calibrated) or "none yet")
            + (". Calibration: " + calib.get("source", "") if calib else "") + ".",
            "FACS rules applied: eye closure shorter than 0.5 s = AU45 (blink), longer = AU43 (eyes closed); AU26 and "
            "AU27 are not scored together.",
            "Experimental (combinations of features, no reference to check against): " + ", ".join(groups["experimental"]) + ".",
            "Head movements (" + ", ".join(groups["head"]) + ") present at 10 degrees from the person's usual head "
            "position (15% size change for forward/back); eye movements (" + ", ".join(groups["gaze"]) + ") from "
            "the iris position. Left/right are the person's own, assuming the video is not mirrored.",
            "Not measurable from face points: AU11, AU19, AU33-AU37 (blow, puff, suck, tongue, lip wipe).",
            "The raw distances and changes from neutral (d_AUxx) are in landmark_features_<person>.csv.",
        ])


METHODS = {m.key: m for m in (MediaPipeAU(), LandmarkAU(), OpenFaceAU(), PyFeatAU())}
