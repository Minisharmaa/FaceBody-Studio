"""
upgrade.py - bring results made by an earlier version up to date, exactly and only once.

Results version 2 (24 Nov 2026):
- MediaPipe head angles are taken from the face transformation matrix in OpenFace's order,
  R = Rx(pitch) . Ry(yaw) . Rz(roll). Earlier versions used Rz . Ry . Rx, which leaks up-down tilt into the turn
  when the head is both turned and tilted (a child looking down at toys). The old angles define the rotation
  exactly, so the new ones are computed from them; nothing is re-analysed.
- summary.csv: face found % and face-measurable seconds come from the chosen face method (OpenFace, Py-Feat ...)
  instead of MediaPipe's tracking, and AU12 episodes per minute use those seconds.
Stamps: summary.json "results_version" (the run) and tracking_summary.json "head_angles" (a shared tracking
folder), so no file is converted twice.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .layout import RunDir, as_dir

VERSION = 2
ANGLES = "xyz"


def _rot(yaw, pitch, roll):
    """Rotation matrices R = Rz(roll) Ry(yaw) Rx(pitch) (the old order) for arrays of angles in degrees."""
    y, p, r = (np.radians(np.asarray(v, float)) for v in (yaw, pitch, roll))
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    R = np.empty(y.shape + (3, 3))
    R[..., 0, 0] = cr * cy;  R[..., 0, 1] = cr * sy * sp - sr * cp;  R[..., 0, 2] = cr * sy * cp + sr * sp
    R[..., 1, 0] = sr * cy;  R[..., 1, 1] = sr * sy * sp + cr * cp;  R[..., 1, 2] = sr * sy * cp - cr * sp
    R[..., 2, 0] = -sy;      R[..., 2, 1] = cy * sp;                 R[..., 2, 2] = cy * cp
    return R


def xyz_angles(R):
    """(yaw, pitch, roll) in degrees for R = Rx(pitch) Ry(yaw) Rz(roll); works on one matrix or a stack."""
    R = np.asarray(R, float)
    yaw = np.degrees(np.arcsin(np.clip(R[..., 0, 2], -1.0, 1.0)))
    pitch = np.degrees(np.arctan2(-R[..., 1, 2], R[..., 2, 2]))
    roll = np.degrees(np.arctan2(-R[..., 0, 1], R[..., 0, 0]))
    return yaw, pitch, roll


def old_to_new(yaw, pitch, roll):
    """Angles saved by versions before 24 Nov 2026 -> the same head rotation in today's order."""
    y, p, r = (np.asarray(v, float) for v in (yaw, pitch, roll))
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(r)
    out = [np.full(y.shape, np.nan) for _ in range(3)]
    if ok.any():
        ny, npi, nr = xyz_angles(_rot(y[ok], p[ok], r[ok]))
        for o, v in zip(out, (ny, npi, nr)):
            o[ok] = np.round(v, 4)
    return out


def fix_face_file(path):
    """Convert the yaw/pitch/roll columns of one face_<person>.csv in place. Returns True if changed."""
    path = Path(path)
    if not path.exists():
        return False
    f = pd.read_csv(path)
    if not all(c in f for c in ("yaw", "pitch", "roll")):
        return False
    f["yaw"], f["pitch"], f["roll"] = old_to_new(f.yaw, f.pitch, f.roll)
    f.to_csv(path, index=False)
    return True


def fix_tracking(folder):
    """Convert a shared tracking folder's face files once (stamp in tracking_summary.json)."""
    folder = Path(folder)
    ts_file = folder / "tracking_summary.json"
    try:
        ts = json.loads(ts_file.read_text())
    except (OSError, ValueError):
        return False
    if ts.get("head_angles") == ANGLES:
        return False
    for f in folder.glob("face_*.csv"):
        fix_face_file(f)
    ts["head_angles"] = ANGLES
    ts_file.write_text(json.dumps(ts, indent=2, default=float))
    return True


def upgrade_run(out_dir):
    """Bring one finished run up to results version 2. Returns a list of what was done (empty: nothing to do)."""
    out_dir = as_dir(out_dir)
    sf = out_dir / "summary.json"
    try:
        summary = json.loads(sf.read_text())
    except (OSError, ValueError):
        return []
    if int(summary.get("results_version", 1)) >= VERSION or summary.get("stage") != "done":
        return []
    labels = summary["labels"]
    done = []
    # 1. head angles in the face files (the run's own and the shared tracking folder's), each once
    if summary.get("head_angles") != ANGLES:
        tracking_files = set()
        if isinstance(out_dir, RunDir) and out_dir.tracking is not None:
            tracking_files = {p.resolve() for p in out_dir.tracking.glob("face_*.csv")}
            if fix_tracking(out_dir.tracking):
                done.append("head angles corrected in the tracking folder")
        own = []
        for lab in labels:
            for name in (f"face_{lab}.csv", f"face_{lab}_tracking.csv"):
                p = Path(out_dir / name)
                if p.exists() and p.resolve() not in tracking_files and p.resolve() not in [q.resolve() for q in own]:
                    own.append(p)
        for p in own:
            fix_face_file(p)
        if own:
            done.append("head angles corrected in this run's face files")
    # 2. per-person measures, head pose file, landmark AUs (they use the head turn), summary and guide
    from .engine import _publish, compute_measures
    try:
        compute_measures(out_dir, labels, float(summary.get("fps") or 30.0))
        if isinstance(out_dir, RunDir):
            _publish(out_dir, labels, summary.get("modules") or {})
    except OSError:
        pass
    method = (summary.get("au_method") or {}).get("method")
    if method == "landmarks":
        from .au_methods import LandmarkAU
        LandmarkAU().run(None, out_dir, labels, None)
        done.append("landmark AUs recomputed with the corrected head turn")
    if (summary.get("modules") or {}).get("face", True):
        from .report import write_reports
        write_reports(out_dir, labels)
        done.append("summary table rewritten (face found % from the chosen face method)")
    # 3. face preprocessing that used MediaPipe's head turn: apply again with the same saved settings
    if method in ("mediapipe", "landmarks"):
        from . import preprocess_face as F
        info = F.saved_info(out_dir)
        if info and info.get("settings"):
            F.run_face(out_dir, labels, info["settings"])
            done.append("face preprocessing applied again with its saved settings")
    summary["results_version"] = VERSION
    summary["head_angles"] = ANGLES
    summary.setdefault("upgrades", []).append({"to_version": VERSION, "done": done})
    sf.write_text(json.dumps(summary, indent=2, default=float))
    return done
