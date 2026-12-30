"""
crops.py — each person's face crop, made once, reviewable, and used by every face method.

Stage 1 (after tracking)   make_crops()        crops_<person>.csv: crop centre/size per analysed frame,
                                                where it came from (face or body pose) and warning flags
Stage 2 (optional review)  segments(), set_segment()   2-second stretches the user can approve,
                                                move/resize or exclude; decisions are saved in the CSV
                           set_frames()        single frames (or a range) left out inside a stretch
                                                (column frame_out = 1); kept apart from the stretch decision
Stage 3 (face analysis)    crop_frames()       the crop images every face method reads
                           mediapipe_on_crops() MediaPipe's face model run on the reviewed crops

Flags come only from the software's own data (no face from MediaPipe, other person's head close,
sudden jumps), never from a comparison with another tool.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

from .layout import RunDir, as_dir, wpath

import cv2
import numpy as np
import pandas as pd

SEGMENT_S = 2.0
FLAG_TEXT = {"pose_only": "face placed from the body pose only (no face found)",
             "other_near": "the other person's head is close",
             "jump": "the crop jumps suddenly",
             "gap": "filled in across a short gap"}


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


def _head_size(p):
    """Face-crop size estimated from the pose (head width and arm length), per row."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hx = np.stack([p[f"k{i}_x"] for i in range(11)], 1)
        hv = np.stack([p[f"k{i}_vis"] for i in range(11)], 1) > 0.3
        spread = np.nanmax(np.where(hv, hx, np.nan), 1) - np.nanmin(np.where(hv, hx, np.nan), 1)
        arm = np.nanmean(np.stack([np.hypot(p[f"k{a}_x"] - p[f"k{b}_x"], p[f"k{a}_y"] - p[f"k{b}_y"])
                                   .where((p[f"k{a}_vis"] > 0.5) & (p[f"k{b}_vis"] > 0.5))
                                   for a, b in ((11, 13), (12, 14))], 1), 1)
    return np.fmax(2.4 * spread, 1.2 * arm)


def crops_path(out_dir, label):
    return as_dir(out_dir) / f"crops_{label}.csv"


def make_crops(out_dir, labels, scale=2.0, smooth=5, fps=None):
    """Write crops_<person>.csv for every person from the tracking results (face and pose files)."""
    out_dir = as_dir(out_dir)
    heads = {}
    for lab in labels:
        heads[lab] = pose_head(pd.read_csv(out_dir / f"pose_{lab}.csv"))
    summary = {}
    for lab in labels:
        f = pd.read_csv(out_dir / f"face_{lab}.csv")
        p = pd.read_csv(out_dir / f"pose_{lab}.csv")
        for c in ("cx", "cy", "w", "h"):          # earlier runs: no columns when the face was never found
            if c not in f:
                f[c] = np.nan
        ok = f.detected == 1
        cx, cy = f.cx.where(ok), f.cy.where(ok)
        side = (np.maximum(f.w, f.h) * scale).where(ok)
        source = pd.Series(np.where(ok, "face", "none"), index=f.index, dtype=object)
        if "k0_x" in p and len(p) == len(f):
            mx, my = heads[lab]
            use = ~ok & (p.detected == 1) & ~np.isnan(mx)
            cx, cy = cx.where(~use, mx), cy.where(~use, my)
            side = side.where(~use, pd.Series(_head_size(p), index=f.index))
            source[use] = "pose"
        known = cx.notna()
        cx = cx.interpolate(limit=15).rolling(smooth, min_periods=1, center=True).mean()
        cy = cy.interpolate(limit=15).rolling(smooth, min_periods=1, center=True).mean()
        side = side.interpolate(limit=15).rolling(15, min_periods=1, center=True).median()
        filled = ~known & cx.notna()
        source[filled] = "gap"
        c = pd.DataFrame({"frame": f.frame, "time_s": f.time_s, "cx": cx.round(1), "cy": cy.round(1),
                          "side": side.round(1), "source": source})
        c.loc[c.cx.isna(), "source"] = "none"
        # ---- flags from the software's own data
        other = [o for o in labels if o != lab]
        near = np.zeros(len(c), bool)
        for o in other:
            ox, oy = heads[o]
            ox, oy = ox[:len(c)], oy[:len(c)]
            near |= (np.abs(ox - c.cx) < 0.75 * c.side) & (np.abs(oy - c.cy) < 0.75 * c.side)
        jump = (np.hypot(c.cx.diff(), c.cy.diff()) > 0.4 * c.side).rolling(5, min_periods=1, center=True).max()
        c["flag_pose_only"] = (c.source == "pose").astype(int)
        c["flag_other_near"] = near.astype(int)
        c["flag_jump"] = jump.fillna(0).astype(int)
        c["flag_gap"] = (c.source == "gap").astype(int)
        c["status"] = np.where(c.source == "none", "none", "auto")    # auto, approved, edited, excluded, none
        c["edit_dx"] = 0.0                                             # user corrections (pixels / factor)
        c["edit_dy"] = 0.0
        c["edit_scale"] = 1.0
        c["frame_out"] = 0                                             # 1 = this single frame left out
        c.to_csv(crops_path(out_dir, lab), index=False)
        summary[lab] = dict(frames=len(c), with_crop=int((c.source != "none").sum()),
                            flagged_segments=int(sum(s["flagged"] for s in segments(c))))
    (out_dir / "crop_review.json").write_text(json.dumps(dict(reviewed=False, people=summary), indent=2))
    return summary


def frame_out(c):
    """1 where the user left that single frame out (older crop files have no such column: none left out)."""
    return c["frame_out"].fillna(0).astype(int) if "frame_out" in c else pd.Series(0, index=c.index)


def load_crops(out_dir, label):
    p = crops_path(out_dir, label)
    return pd.read_csv(p) if p.exists() else None


def segments(c, seg_s=SEGMENT_S):
    """Group a crop track into stretches of seg_s seconds for review."""
    seg = (c.time_s // seg_s).astype(int)
    out = []
    for k, g in c.groupby(seg):
        has = g[g.source != "none"]
        if has.empty:
            continue
        reasons = [FLAG_TEXT[f] for f in ("pose_only", "other_near", "jump", "gap")
                   if g[f"flag_{f}"].mean() > 0.2]
        st = g.status[g.source != "none"]
        status = "excluded" if (st == "excluded").all() else "edited" if (st == "edited").any() else \
            "approved" if (st == "approved").all() else "auto"
        mid = has.iloc[len(has) // 2]
        out.append(dict(segment=int(k), start_s=float(g.time_s.min()), end_s=float(g.time_s.max()),
                        rows=g.index.tolist(), mid_frame=int(mid.frame), flagged=bool(reasons),
                        reasons=reasons, status=status, frames=[int(f) for f in g.frame],
                        n_out=int(frame_out(c).loc[has.index].sum())))
    return out


def set_segment(out_dir, label, seg, action, dx=0.0, dy=0.0, scale=1.0):
    """Save a review decision for one stretch: approve, exclude, edit (move/resize) or reset."""
    c = load_crops(out_dir, label)
    rows = [r for r in seg["rows"] if c.at[r, "source"] != "none"]
    if action == "reset":
        c.loc[rows, ["edit_dx", "edit_dy", "edit_scale"]] = [0.0, 0.0, 1.0]
        c.loc[rows, "status"] = "auto"
        c.loc[rows, "frame_out"] = 0                    # reset also puts back single frames left out
    elif action == "exclude":
        c.loc[rows, "status"] = "excluded"
    elif action == "approve":
        c.loc[rows, "status"] = [("edited" if c.at[r, "status"] == "edited" else "approved") for r in rows]
    elif action == "edit":
        c.loc[rows, ["edit_dx", "edit_dy", "edit_scale"]] = [float(dx), float(dy), float(scale)]
        c.loc[rows, "status"] = "edited"
    c.to_csv(crops_path(out_dir, label), index=False)
    return c


def set_frames(out_dir, label, frames, out=True):
    """Leave single analysed frames out of the face analysis (out=True) or put them back (out=False).
    `frames` are video frame numbers; frames without a crop are ignored. Returns how many rows changed."""
    c = load_crops(out_dir, label)
    c["frame_out"] = frame_out(c)
    pick = c.frame.isin([int(f) for f in frames]) & (c.source != "none")
    n = int((c.loc[pick, "frame_out"] != int(out)).sum())
    c.loc[pick, "frame_out"] = int(out)
    c.to_csv(crops_path(out_dir, label), index=False)
    return n


def mark_reviewed(out_dir, labels, reviewed=True):
    p = as_dir(out_dir) / "crop_review.json"
    info = json.loads(p.read_text()) if p.exists() else {}
    info["reviewed"] = reviewed
    counts = {}
    for lab in labels:
        c = load_crops(out_dir, lab)
        if c is not None:
            counts[lab] = c.status.value_counts().to_dict()
            counts[lab]["single frames left out"] = int(frame_out(c).sum())
    info["decisions"] = counts
    p.write_text(json.dumps(info, indent=2))


def crop_box(row, W, H):
    """Crop box (x0, y0, x1, y1) in frame pixels for one row, with the user's corrections applied."""
    s = max(48.0, float(row.side) * float(row.get("edit_scale", 1.0) or 1.0))
    cx = float(row.cx) + float(row.get("edit_dx", 0.0) or 0.0)
    cy = float(row.cy) + float(row.get("edit_dy", 0.0) or 0.0)
    return cx, cy, s, (int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2)))


def crop_frames(video, out_dir, label, size=256, every_n_rows=1, masker=None, other_label=None,
                with_geometry=False):
    """Yield (row, crop image or None[, geometry]) for every analysed frame of one person, using the
    reviewed crop track. Excluded stretches and frames without a crop give None.
    geometry = (x0, y0, k, pad_left, pad_top, cx, cy, side, other_x, other_y) maps crop points back."""
    c = load_crops(out_dir, label)
    fo = frame_out(c)
    ohx = ohy = None
    if other_label is not None and (as_dir(out_dir) / f"pose_{other_label}.csv").exists():
        ohx, ohy = pose_head(pd.read_csv(as_dir(out_dir) / f"pose_{other_label}.csv"))
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    next_pos = None
    for i, r in c.iloc[::every_n_rows].iterrows():
        fr = int(r.frame)
        if next_pos is not None and 0 <= fr - next_pos <= 8:
            for _ in range(fr - next_pos):
                cap.grab()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        good, img = cap.read()
        next_pos = fr + 1 if good else None
        if (not good or r.status in ("excluded", "none") or fo.at[i] == 1 or not np.isfinite(r.cx)
                or not np.isfinite(r.side)):
            yield (r, None, None) if with_geometry else (r, None)
            continue
        cx, cy, s, (x0, y0, x1, y1) = crop_box(r, W, H)
        ox = oy = np.nan
        if ohx is not None and i < len(ohx):
            ox, oy = ohx[i], ohy[i]
        if masker is not None and ox == ox and abs(ox - cx) < 0.75 * s and abs(oy - cy) < 0.75 * s:
            img = masker.grey_out_other(img, (cx, cy), (ox, oy))
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            yield (r, None, None) if with_geometry else (r, None)
            continue
        k = size / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
        ph, pw = size - crop.shape[0], size - crop.shape[1]
        crop = cv2.copyMakeBorder(crop, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_CONSTANT)
        if with_geometry:
            yield r, crop, (x0, y0, k, pw // 2, ph // 2, cx, cy, s, ox, oy)
        else:
            yield r, crop
    cap.release()


def mediapipe_on_crops(video, out_dir, labels, settings, progress=lambda f, m="": None, should_stop=lambda: False):
    """Stage 3 for MediaPipe: run the face model on each person's reviewed crops (one face per crop, so it
    is not competing with the other person's face) and rewrite face_<person>.csv and the face mesh.
    The tracking-stage face files are kept as face_<person>_tracking.csv."""
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    from .au_methods import OtherPersonMask
    from .engine import _img, compute_measures, face_row, faces_from
    out_dir = as_dir(out_dir)
    size = 256
    for li, lab in enumerate(labels):
        if load_crops(out_dir, lab) is None:
            continue
        det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=settings.face_model),
            running_mode=vision.RunningMode.IMAGE, num_faces=2, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True, min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4))
        other = next((o for o in labels if o != lab), None)
        masker = OtherPersonMask(settings.pose_model) if other and settings.extra.get("mask_other", True) else None
        old = wpath(out_dir, f"face_{lab}.csv")       # the run's own face file (new layout: work\)
        if not isinstance(out_dir, RunDir):             # older layout: keep tracking's version beside it
            keep = out_dir / f"face_{lab}_tracking.csv"
            if not keep.exists():
                old.replace(keep)
        rows, meshes, frames = [], [], []
        no_mesh = np.full((478, 3), np.nan, np.float32)
        total = len(load_crops(out_dir, lab))
        for n, (r, crop, g) in enumerate(crop_frames(video, out_dir, lab, size=size, masker=masker,
                                                     other_label=other, with_geometry=True)):
            if should_stop():
                break
            face = None
            if crop is not None:
                x0, y0, k, pl, pt, cx, cy, s, ox, oy = g
                found = faces_from(det.detect(_img(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))),
                                   x0 - pl / k, size / k, size / k, y0=y0 - pt / k)
                best = None
                for fc in found:                      # the face nearest the crop centre, and nearer this person
                    d = np.hypot(*(fc["center"] - (cx, cy)))
                    if d > 0.35 * s or (ox == ox and np.hypot(*(fc["center"] - (ox, oy))) < d):
                        continue
                    if best is None or d < best[0]:
                        best = (d, fc)
                face = best[1] if best else None
            if face is not None:
                face["src"] = "crop"
            rows.append(face_row(int(r.frame), float(r.time_s), face))
            meshes.append(face["pts"][:478].astype(np.float32) if face is not None and len(face["pts"]) >= 478 else no_mesh)
            frames.append(int(r.frame))
            if n % 50 == 0:
                progress((li + n / max(total, 1)) / len(labels), f"Face analysis on {lab}'s crops…")
        det.close()
        if masker:
            masker.close()
        pd.DataFrame(rows).to_csv(old, index=False)
        np.savez_compressed(wpath(out_dir, f"facemesh_{lab}.npz"), frames=np.array(frames),
                            points=np.stack(meshes).astype(np.float32) if meshes else np.zeros((0, 478, 3)))
    fps = json.loads((out_dir / "summary.json").read_text()).get("fps", 30.0) if (out_dir / "summary.json").exists() else 30.0
    compute_measures(out_dir, labels, fps)


def approve_unflagged(out_dir, label):
    """Approve every stretch without a warning that the user has not decided on yet."""
    c = load_crops(out_dir, label)
    n = 0
    for sg in segments(c):
        if not sg["flagged"] and sg["status"] == "auto":
            rows = [r for r in sg["rows"] if c.at[r, "source"] != "none"]
            c.loc[rows, "status"] = "approved"
            n += 1
    c.to_csv(crops_path(out_dir, label), index=False)
    return n


def approve_rest(out_dir, label):
    """Approve every stretch the user has not decided on yet, flagged ones included. Excluded and edited
    stretches stay as they are. Returns (stretches approved, of which flagged)."""
    c = load_crops(out_dir, label)
    n = nf = 0
    for sg in segments(c):
        if sg["status"] == "auto":
            rows = [r for r in sg["rows"] if c.at[r, "source"] != "none"]
            if rows:
                c.loc[rows, "status"] = "approved"
                n += 1
                nf += int(bool(sg["flagged"]))
    c.to_csv(crops_path(out_dir, label), index=False)
    return n, nf


_CSV = {}                    # path -> (modified time, table), so stepping frame by frame does not re-read files


def _cached(path, heads=False):
    """The table at `path` (re-read only when the file changed); with heads=True also its pose head centres.
    `path` is the real file, whatever the results layout calls it (pose_X.csv, body_tracking_X.csv ...)."""
    path = Path(path)
    t = path.stat().st_mtime_ns
    key = (path, heads)
    if key not in _CSV or _CSV[key][0] != t:
        tab = pd.read_csv(path)
        _CSV[key] = (t, tab, pose_head(tab) if heads else None)
    return _CSV[key][1:]


def review_frame(video, out_dir, label, seg, colour=(40, 140, 255), other_label=None, cap=None, frame=None):
    """One frame of a stretch (the middle one, or `frame`) with this person's crop box drawn on it, for the
    review screen. Returns (image, (cx, cy, side)) in frame pixels; the box includes the user's corrections.
    A frame without a crop returns (image, None). Excluded stretches and frames left out get a grey box."""
    c, _ = _cached(crops_path(out_dir, label))
    hit = c[c.frame == (seg["mid_frame"] if frame is None else int(frame))]
    if hit.empty:
        return None, None
    row = hit.iloc[0]
    own = cap is None
    cap = cap or cv2.VideoCapture(str(video))
    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != int(row.frame):    # the next frame: just read on, no seek
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.frame))
    ok, img = cap.read()
    if own:
        cap.release()
    if not ok:
        return None, None
    H, W = img.shape[:2]
    if row.source == "none" or not np.isfinite(row.cx) or not np.isfinite(row.side):
        return img, None
    cx, cy, s, (x0, y0, x1, y1) = crop_box(row, W, H)
    if other_label is not None and (as_dir(out_dir) / f"pose_{other_label}.csv").exists():
        p, (ox, oy) = _cached(as_dir(out_dir) / f"pose_{other_label}.csv", heads=True)
        i = int(np.flatnonzero(p.frame.values == row.frame)[0]) if (p.frame.values == row.frame).any() else None
        if i is not None and np.isfinite(ox[i]):
            cv2.drawMarker(img, (int(ox[i]), int(oy[i])), (200, 200, 200), cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
    excluded = seg["status"] == "excluded" or int(row.get("frame_out", 0) or 0) == 1
    th = max(2, int(round(H / 540)))                      # line width that stays visible on 4K frames
    cv2.rectangle(img, (x0, y0), (x1, y1), (120, 120, 120) if excluded else colour, th, cv2.LINE_AA)
    if int(row.get("frame_out", 0) or 0) == 1:
        fs = max(0.8, H / 700)
        ty = y0 - int(14 * fs) if y0 > int(40 * fs) else y0 + int(40 * fs)     # above the box, or inside it
        for col, w in (((255, 255, 255), 4 * th), ((40, 40, 40), 2 * th)):
            cv2.putText(img, "left out", (x0 + 8, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, col, w, cv2.LINE_AA)
    return img, (cx, cy, s)


_THUMBS = {}                 # (video, label, frame, box, status, size) -> picture; kept while the app runs


def thumbnails(video, out_dir, label, segs, size=104):
    """One small crop picture per stretch (what the face model will see). Pictures already made in this
    session are re-used, and the video is read forwards (skipping, not seeking, over short gaps), which is
    much faster than seeking to every stretch."""
    c = load_crops(out_dir, label)
    cap = None
    W = H = None
    out = [None] * len(segs)
    todo = []
    for i, sg in enumerate(segs):
        row = c[c.frame == sg["mid_frame"]].iloc[0]
        key = (str(video), label, int(row.frame), round(float(row.cx), 1), round(float(row.cy), 1),
               round(float(row.side), 1), float(row.get("edit_dx", 0) or 0), float(row.get("edit_dy", 0) or 0),
               float(row.get("edit_scale", 1) or 1), sg["status"], size)
        if key in _THUMBS:
            out[i] = _THUMBS[key]
        else:
            todo.append((int(row.frame), i, row, key, sg))
    if todo:
        cap = cv2.VideoCapture(str(video))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        pos = -1
        for frame, i, row, key, sg in sorted(todo, key=lambda t: t[0]):
            if pos < 0 or frame < pos or frame - pos > 90:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            else:
                for _ in range(frame - pos):
                    cap.grab()
            ok, img = cap.read()
            pos = frame + 1
            if not ok:
                out[i] = np.full((size, size, 3), 40, np.uint8)
                pos = -1
                continue
            _, _, _, (x0, y0, x1, y1) = crop_box(row, W, H)
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                out[i] = np.full((size, size, 3), 40, np.uint8)
                continue
            k = size / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
            ph, pw = size - crop.shape[0], size - crop.shape[1]
            crop = cv2.copyMakeBorder(crop, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_CONSTANT)
            if sg["status"] == "excluded":
                crop = (crop * 0.35).astype(np.uint8)
            if len(_THUMBS) > 4000:
                _THUMBS.clear()
            _THUMBS[key] = out[i] = crop
        cap.release()
    return out
