"""
quality.py — video checks before analysis, and usable-frame filtering after it.

Before:  check_video()   frame rate, steady timing, readable frames, light, sharpness, face size
         batch_notes()   frame rates that differ from the rest of the batch
After:   frame_quality() per-frame "usable" flags with the reason a frame was left out
         write_quality() quality_<person>.csv + a short summary per person

Ratings: "good", "check" (amber) or "problem" (red). Nothing is changed or deleted; the
ratings and usable flags only inform the user and are written next to the results.
"""
from __future__ import annotations

import json
from pathlib import Path

from .layout import as_dir, wpath

import cv2
import numpy as np
import pandas as pd

RATING_ORDER = {"good": 0, "check": 1, "problem": 2}
FACE_PX_CHECK, FACE_PX_PROBLEM = 60, 40          # face width in pixels below which AUs get unreliable

# Head turn limit per AU method (degrees; None = no limit). FaceReader asks for faces within 30° of frontal;
# on our development videos MediaPipe's agreement with OpenFace fell to about zero beyond 30°, while OpenFace
# kept finding faces (75-86%) with its highest confidence at 30-45°. Users can change these in the app.
HEAD_TURN_DEFAULT = {"mediapipe": 30.0, "landmarks": 30.0, "pyfeat": 30.0, "openface": 45.0}
DEFAULT_FILTER = dict(min_openface_confidence=0.80, max_head_turn_deg="method", min_face_px=FACE_PX_PROBLEM,
                      min_body_visibility=0.5, min_usable_pct=50.0, strict_body_points=True)


def resolve_filter(opts=None, method="mediapipe"):
    """The filter actually used: the user's settings, with the head-turn limit for this AU method filled in."""
    o = {**DEFAULT_FILTER, **(opts or {})}
    if o["max_head_turn_deg"] == "method":
        o["max_head_turn_deg"] = HEAD_TURN_DEFAULT.get(method, 30.0)
    return o


def _worse(a, b):
    return a if RATING_ORDER[a] >= RATING_ORDER[b] else b


def _frame_timing(cap, n=240):
    """Timestamps of the first n frames: a steady video has equal gaps; a variable-frame-rate one does not."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ts = []
    for _ in range(n):
        ok = cap.grab()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    gaps = np.diff(np.asarray(ts, float))
    gaps = gaps[gaps > 0]
    if len(gaps) < 20:
        return None, None
    return float(1000.0 / np.median(gaps)), float(np.std(gaps) / np.mean(gaps))


def _head_widths(bgr, pose):
    """Approximate face width (pixels) of each person in a frame, from the body model's ear and eye points."""
    import mediapipe as mp
    H, W = bgr.shape[:2]
    res = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    out = []
    for lm in res.pose_landmarks:
        p = np.array([[q.x * W, q.y * H, q.visibility or 0] for q in lm])
        if p[7, 2] > 0.5 and p[8, 2] > 0.5:
            out.append(float(np.hypot(*(p[7, :2] - p[8, :2]))))
        elif p[2, 2] > 0.5 and p[5, 2] > 0.5:
            out.append(2.2 * float(np.hypot(*(p[2, :2] - p[5, :2]))))
    return out


def check_video(path, pose_model=None, samples=12, n_people=2):
    """Look at a video before analysis (n_people = 1 or 2 people followed). Returns a dict with the
    measurements, a rating and plain notes."""
    path = Path(path)
    q = dict(file=path.name, rating="good", notes=[])
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        q.update(rating="problem", notes=["The video cannot be opened."])
        return q
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    q.update(fps=round(fps, 2), frames=n, width=W, height=H, duration_s=round(n / fps, 1) if fps else None)
    rot = cap.get(getattr(cv2, "CAP_PROP_ORIENTATION_META", -1)) if hasattr(cv2, "CAP_PROP_ORIENTATION_META") else 0
    q["rotation_deg"] = int(rot or 0)

    def flag(level, text):
        q["rating"] = _worse(q["rating"], level)
        q["notes"].append(text)

    if not fps or n <= 0:
        flag("problem", "The video reports no frame rate or no frames.")
        cap.release()
        return q
    measured, jitter = _frame_timing(cap)
    q.update(measured_fps=round(measured, 2) if measured else None, timing_jitter=round(jitter, 3) if jitter else None)
    if jitter is not None and (jitter > 0.15 or abs(measured - fps) / fps > 0.05):
        flag("check", "Variable frame rate (common in phone and Zoom recordings): frame times are uneven, so "
                      "timings can be off. Converting the video to a constant frame rate is recommended.")
    if q["rotation_deg"]:
        flag("check", f"The video is stored rotated by {q['rotation_deg']}°; check that it shows upright in the app.")
    if min(W, H) < 360:
        flag("check", f"Low resolution ({W}×{H}): faces will be small.")

    pose = None
    if pose_model and Path(pose_model).exists():
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(pose_model)),
            running_mode=vision.RunningMode.IMAGE, num_poses=2,
            min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4))
    bright, sharp, faces, unread, two_people = [], [], [], 0, 0
    for k in range(samples):
        fr = int((k + 0.5) * n / samples)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        if not ok:
            unread += 1
            continue
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bright.append(float(grey.mean()))
        sharp.append(float(cv2.Laplacian(cv2.resize(grey, (640, int(640 * H / W))), cv2.CV_64F).var()))
        if pose is not None:
            w = _head_widths(img, pose)
            two_people += len(w) >= n_people
            if w:                                         # dyad: the smaller face (usually the child) limits
                faces.append(min(w) if n_people > 1 else max(w))       # quality; one person: the largest
    cap.release()
    if pose is not None:
        pose.close()
    q.update(unreadable_samples=unread, brightness=round(np.median(bright), 1) if bright else None,
             sharpness=round(np.median(sharp), 1) if sharp else None,
             smaller_face_px=round(np.median(faces), 1) if faces else None,
             two_people_pct=round(100 * two_people / max(1, samples - unread), 0) if pose is not None else None)
    if unread:
        flag("problem" if unread > samples / 3 else "check", f"{unread} of {samples} test frames could not be read.")
    if bright and q["brightness"] < 50:
        flag("check", "The video is dark; faces may be found less often.")
    elif bright and q["brightness"] > 215:
        flag("check", "The video is very bright (overexposed).")
    if sharp and q["sharpness"] < 8:
        flag("check", "The video looks blurry; small facial movements may be missed.")
    if faces:
        if q["smaller_face_px"] < FACE_PX_PROBLEM:
            flag("problem", f"Faces are very small (about {q['smaller_face_px']:.0f} pixels wide); action units "
                            "will be unreliable.")
        elif q["smaller_face_px"] < FACE_PX_CHECK:
            flag("check", f"Faces are small (about {q['smaller_face_px']:.0f} pixels wide); action units may be "
                          "less reliable.")
    elif pose is not None:
        flag("check", "No faces could be measured in the test frames.")
    if q.get("two_people_pct") is not None and q["two_people_pct"] < 50:
        flag("check", (f"Both people were visible in only {q['two_people_pct']:.0f}% of the test frames." if n_people > 1
                       else f"The person was visible in only {q['two_people_pct']:.0f}% of the test frames."))
    if not q["notes"]:
        q["notes"].append("No problems found.")
    return q


def batch_notes(checks):
    """Notes that only make sense across a batch: frame rates that differ from most videos.
    Safe to call again whenever a video is added; earlier batch notes are replaced."""
    for c in checks:
        c.setdefault("base_rating", c.get("rating", "good"))
        c.setdefault("base_notes", list(c.get("notes", [])))
        c["rating"], c["notes"] = c["base_rating"], list(c["base_notes"])
    rates = [round(c["fps"]) for c in checks if c.get("fps")]
    if len(rates) < 2:
        return
    common = max(sorted(set(rates)), key=rates.count)
    if rates.count(common) == 1:
        return                                     # no majority yet
    for c in checks:
        if c.get("fps") and round(c["fps"]) != common:
            c["rating"] = _worse(c["rating"], "check")
            c["notes"] = [n for n in c["notes"] if n != "No problems found."]
            c["notes"].append(f"Frame rate {c['fps']:g} fps differs from most videos ({common} fps). This is fine: "
                              "every video is analysed at the same number of frames per second.")


def quality_table(checks):
    cols = ["file", "rating", "fps", "measured_fps", "timing_jitter", "width", "height", "duration_s",
            "smaller_face_px", "two_people_pct", "brightness", "sharpness", "unreadable_samples", "rotation_deg"]
    rows = [{**{k: c.get(k) for k in cols}, "notes": " | ".join(c.get("notes", []))} for c in checks]
    return pd.DataFrame(rows, columns=cols + ["notes"])


# ------------------------------------------------------------------ after analysis
def frame_quality(out_dir, label, other_label=None, opts=None, method="mediapipe"):
    """Per analysed frame: is this person's face usable for AUs, and is their body usable for movement?
    Returns a DataFrame with usable_face, usable_body and the reasons a frame was left out."""
    o = resolve_filter(opts, method)
    out_dir = as_dir(out_dir)
    face = pd.read_csv(out_dir / f"face_{label}.csv")
    pose = pd.read_csv(out_dir / f"pose_{label}.csv")
    au = pd.read_csv(out_dir / f"au_{label}.csv") if (out_dir / f"au_{label}.csv").exists() else None
    flagged = pd.read_csv(out_dir / "flagged_frames.csv") if (out_dir / "flagged_frames.csv").exists() else None
    q = pd.DataFrame({"frame": face.frame, "time_s": face.time_s})
    reasons = [[] for _ in range(len(q))]

    def add(mask, text):
        for i in np.flatnonzero(np.asarray(mask, bool)):
            reasons[i].append(text)

    found = (au.set_index("frame").face_found.reindex(q.frame).fillna(0).values == 1) if au is not None \
        else (face.detected.values == 1)
    add(~found, "no face")
    if au is not None and "openface_confidence" in au:
        conf = au.set_index("frame").openface_confidence.reindex(q.frame).values
        add(found & (conf < o["min_openface_confidence"]), "low OpenFace confidence")
    yaw = face["yaw"].values if "yaw" in face else np.full(len(q), np.nan)
    if au is not None and "openface_pose_Ry" in au:              # OpenFace's head turn (radians) when available
        ry = au.set_index("frame").openface_pose_Ry.reindex(q.frame).values
        yaw = np.where(np.isfinite(ry), np.degrees(ry), yaw)
    if au is not None and "pyfeat_pose_yaw" in au:               # Py-Feat's own head turn (degrees)
        py = au.set_index("frame").pyfeat_pose_yaw.reindex(q.frame).values
        yaw = np.where(np.isfinite(py), py, yaw)
    if o["max_head_turn_deg"] not in (None, 0, "off"):
        yaw = np.asarray(yaw, float)
        add(found & (np.abs(yaw) > float(o["max_head_turn_deg"])), "head turned away")
        add(found & ~np.isfinite(yaw), "head turn unknown")       # never counted as usable
    if "w" in face:
        add(found & (face.w.values < o["min_face_px"]), "face too small")
    if flagged is not None and len(flagged):
        mine = flagged[flagged["flags"].astype(str).str.contains(f"{label}:", regex=False)]
        add(q.frame.isin(set(mine.frame)), "identity uncertain")
    q["usable_face"] = [int(not r) for r in reasons]
    body_vis = pose[["k11_vis", "k12_vis"]].mean(axis=1) if "k11_vis" in pose \
        else pd.Series(0.0, index=pose.index)                       # both shoulders: the torso is tracked
    q["usable_body"] = ((pose.detected.values == 1) & (body_vis.values >= o["min_body_visibility"])).astype(int)
    q["face_left_out_because"] = ["; ".join(r) for r in reasons]
    return q


def write_quality(out_dir, labels, opts=None, modules=None, method=None):
    """quality_<person>.csv per person and quality_summary.json; returns the summary.
    modules: analyses switched off (face/body) get empty usable columns instead of zeros."""
    out_dir = as_dir(out_dir)
    if method is None:                               # read it from the results (au_info.json)
        try:
            method = json.loads((out_dir / "au_info.json").read_text()).get("method", "mediapipe")
        except Exception:
            method = "mediapipe"
    o = resolve_filter(opts, method)
    m = {"face": True, "body": True, **(modules or {})}
    summary = dict(filter=o, people={}, modules=m)
    for lab in labels:
        other = next((l for l in labels if l != lab), None)
        q = frame_quality(out_dir, lab, other, o, method)
        if not m["face"]:
            q["usable_face"], q["face_left_out_because"] = np.nan, "face analysis switched off"
        if not m["body"]:
            q["usable_body"] = np.nan
        q.to_csv(out_dir / f"quality_{lab}.csv", index=False)
        found = q.face_left_out_because.str.contains("no face") == False   # noqa: E712
        why = pd.Series([r for rs in q.face_left_out_because[found] for r in rs.split("; ") if r]).value_counts()
        pct = lambda col: round(100 * float(q[col].mean()), 1) if q[col].notna().any() else None   # noqa: E731
        s = dict(usable_face_pct=pct("usable_face"), usable_body_pct=pct("usable_body"),
                 faces_left_out_by_reason={k: int(v) for k, v in why.items()})
        s["warning"] = (f"Only {s['usable_face_pct']:.0f}% of frames have a usable face (below {o['min_usable_pct']:.0f}%)."
                        if s["usable_face_pct"] is not None and s["usable_face_pct"] < o["min_usable_pct"] else "")
        summary["people"][lab] = s
    (out_dir / "quality_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def reapply(out_dir, opts=None):
    """Apply a (changed) quality filter to finished results without re-analysing: rewrites the quality
    files, the usable-frame columns of summary.csv and the quality part of summary.json."""
    out_dir = as_dir(out_dir)
    summary = json.loads((out_dir / "summary.json").read_text())
    labels = summary["labels"]
    strict = {**DEFAULT_FILTER, **(opts or {})}["strict_body_points"]
    body_on = (summary.get("modules") or {}).get("body", True)
    if body_on and bool(summary.get("strict_body_points", False)) != bool(strict) and all(
            (out_dir / f"pose_{l}_mediapipe.csv").exists() for l in labels):
        from .body_models import body_key, use_body_model
        use_body_model(out_dir, labels, body_key(summary), summary["fps"], strict=strict)
        summary["strict_body_points"] = bool(strict)
        from .report import write_reports
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        write_reports(out_dir, labels)
    qs = write_quality(out_dir, labels, opts, summary.get("modules"))
    summary["quality"] = qs
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    sc = out_dir / "summary.csv"
    if sc.exists():
        t = pd.read_csv(sc)
        if (summary.get("modules") or {}).get("face", True):
            t["usable_face_pct"] = t.person.map(lambda p: qs["people"].get(p, {}).get("usable_face_pct"))
        if body_on:
            t["usable_body_pct"] = t.person.map(lambda p: qs["people"].get(p, {}).get("usable_body_pct"))
        t.to_csv(sc, index=False)
    return summary
